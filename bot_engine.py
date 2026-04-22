"""
Bot Engine — main trading loop running in a background thread.
Fetches data, computes indicators, detects signals, executes trades.
"""

import csv
import json
import os
import queue
import threading
import time
from datetime import datetime
from typing import Optional

import pandas as pd

from mexc_api import MexcAPI
from indicators import add_indicators
from strategy import detect_trend, detect_entry, Signal
from regime_detector import RegimeDetector

CONFIG_PATH = "config.json"
TRADE_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trade_log.csv")


class BotEngine:
    def __init__(self):
        self.api: Optional[MexcAPI] = None
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self.config: dict = {}

        # Shared state (read by UI)
        self.current_trend = "N/A"
        self.current_signal = "Đang chờ..."
        self.current_price = 0.0
        self.balance = 0.0
        self.indicator_values: dict = {}
        self.trend_data: Optional[pd.DataFrame] = None
        self.entry_data: Optional[pd.DataFrame] = None
        self.positions: list = []

        # Logging
        self.log_queue: queue.Queue = queue.Queue()

        # Cooldown
        self.last_trade_time = 0

        # Candle-close wait (sau khi đóng lệnh, chờ hết nến 1m hiện tại)
        self._had_position: bool = False
        self._wait_for_candle_ts: int = 0  # open-timestamp của nến 1m khi lệnh đóng

        # Partial TP tracking
        self._partial_tp_done: bool = False  # Đã chốt TP1 chưa
        self._active_signal: Optional[Signal] = None  # Signal của lệnh đang mở
        self._entry_vol: str = ""  # Volume ban đầu (string)
        self._half_vol: str = ""   # Nửa volume (string)

        # Contract info cache
        self._contract_detail: Optional[dict] = None

        # Separate fetch timers
        self._last_trend_fetch: float = 0
        self._trend_fetch_interval: float = 10  # 15m data mỗi 10s
        self._entry_fetch_interval: float = 3   # 1m data mỗi 3s

        # HMM Regime Detection
        self._regime_detector: Optional[RegimeDetector] = None
        self.current_regime: str = "UNKNOWN"

    # ─── Config ──────────────────────────────────────────────

    def load_config(self, path: str = CONFIG_PATH) -> dict:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        return self.config

    def save_config(self, config: dict, path: str = CONFIG_PATH):
        self.config = config
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    # ─── Logging ─────────────────────────────────────────────

    def log(self, message: str, level: str = "INFO"):
        ts = datetime.now().strftime("%H:%M:%S")
        msg = f"[{ts}] [{level}] {message}"
        self.log_queue.put(msg)

    def log_trade(self, action: str, side: str, entry: float, tp: float, sl: float,
                  vol: str, trend: str = "", regime: str = "", reason: str = "",
                  pnl: str = "", close_price: float = 0, close_reason: str = ""):
        """Ghi log lệnh vào file CSV."""
        file_exists = os.path.exists(TRADE_LOG_PATH)
        with open(TRADE_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "time", "action", "side", "entry", "tp", "sl", "vol",
                    "close_price", "close_reason", "pnl", "trend_15m", "regime",
                    "reason"
                ])
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                action, side, f"{entry:.2f}", f"{tp:.2f}", f"{sl:.2f}", vol,
                f"{close_price:.2f}" if close_price else "",
                close_reason, pnl, trend, regime, reason
            ])

    # ─── API init ────────────────────────────────────────────

    def init_api(self):
        self.api = MexcAPI(
            u_id=self.config.get("u_id", ""),
            proxy=self.config.get("proxy", "")
        )

    # ─── Data fetching ───────────────────────────────────────

    def fetch_data(self, timeframe: str, limit: int = 100) -> Optional[pd.DataFrame]:
        symbol = self.config.get("symbol", "XAUT_USDT")
        raw = self.api.get_klines(symbol, timeframe, limit)

        if not raw:
            return None

        # Parse parallel-array format: {time:[], open:[], close:[], ...}
        if isinstance(raw, dict) and 'time' in raw:
            times = raw.get('time', [])
            if not times:
                return None
            df = pd.DataFrame({
                'time': times,
                'open': [float(x) for x in raw.get('open', [])],
                'high': [float(x) for x in raw.get('high', [])],
                'low': [float(x) for x in raw.get('low', [])],
                'close': [float(x) for x in raw.get('close', [])],
                'volume': [float(x) for x in raw.get('vol', [])]
            })
        elif isinstance(raw, list) and raw:
            if isinstance(raw[0], dict):
                df = pd.DataFrame(raw)
                for c in ['open', 'high', 'low', 'close']:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors='coerce')
                if 'vol' in df.columns:
                    df = df.rename(columns={'vol': 'volume'})
            elif isinstance(raw[0], (list, tuple)):
                cols = ['time', 'open', 'close', 'high', 'low', 'volume', 'amount']
                df = pd.DataFrame(raw, columns=cols[:len(raw[0])])
                for c in ['open', 'high', 'low', 'close', 'volume']:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors='coerce')
            else:
                return None
        else:
            return None

        if df.empty:
            return None

        df = df.sort_values('time').reset_index(drop=True)

        df = add_indicators(
            df,
            ema_fast=self.config.get("ema_fast", 5),
            ema_mid=self.config.get("ema_mid", 10),
            ema_slow=self.config.get("ema_slow", 20),
            bb_period=self.config.get("bb_period", 20),
            bb_std=self.config.get("bb_std", 2.0)
        )
        return df

    # ─── Contract & volume ───────────────────────────────────

    def get_contract_info(self) -> dict:
        symbol = self.config.get("symbol", "XAUT_USDT")
        self._contract_detail = self.api.get_contract_detail(symbol)
        return self._contract_detail

    def calculate_volume(self, entry_price: float) -> str:
        usdt_size = self.config.get("position_size_usdt", 5)
        leverage = self.config.get("leverage", 10)

        if not self._contract_detail:
            self.get_contract_info()

        contract_size = 1.0
        vol_unit = 1.0
        if self._contract_detail:
            contract_size = float(self._contract_detail.get("contractSize", 1))
            vol_unit = float(self._contract_detail.get("volUnit", 1))

        if entry_price <= 0 or contract_size <= 0:
            return "1"

        raw_vol = (usdt_size * leverage) / (entry_price * contract_size)
        if vol_unit > 0:
            vol = max(vol_unit, round(raw_vol / vol_unit) * vol_unit)
        else:
            vol = max(1, int(raw_vol))

        return str(int(vol)) if vol == int(vol) else str(vol)

    def round_price(self, price: float) -> float:
        if not self._contract_detail:
            return round(price, 2)
        price_unit = float(self._contract_detail.get("priceUnit", 0.01))
        if price_unit > 0:
            return round(round(price / price_unit) * price_unit, 8)
        return round(price, 2)

    # ─── Position check ──────────────────────────────────────

    def has_open_position(self) -> bool:
        symbol = self.config.get("symbol", "XAUT_USDT")
        try:
            self.positions = self.api.get_positions()
            for pos in self.positions:
                if pos.get("symbol") == symbol:
                    return True
        except:
            pass
        return False

    # ─── Trade execution ─────────────────────────────────────

    def execute_trade(self, signal: Signal):
        symbol = self.config.get("symbol", "XAUT_USDT")
        leverage = self.config.get("leverage", 10)
        open_type = 1 if self.config.get("margin_type") == "isolated" else 2

        max_pos = self.config.get("max_positions", 1)
        active = sum(1 for p in self.positions if p.get("symbol") == symbol)
        if active >= max_pos:
            self.log(f"Đã đạt giới hạn {max_pos} vị thế, bỏ qua", "WARN")
            return

        # SAFETY: Hủy toàn bộ trigger orders cũ trước khi mở lệnh mới
        # Tránh trigger SL/TP cũ chồng lên trigger mới → gây mở vị thế ngược
        try:
            self.api.cancel_all_trigger_orders(symbol)
            self.log("Đã hủy trigger orders cũ trước khi mở lệnh mới", "INFO")
        except Exception as e:
            self.log(f"Lỗi hủy trigger cũ: {e} — tiếp tục mở lệnh", "WARN")

        # VERIFY: kiểm tra thực sự đã sạch triggers (retry tối đa 3 lần)
        for _check in range(3):
            try:
                leftover = self.api.get_trigger_orders(symbol)
                # MEXC state: 1=chờ trigger (active), 2=đã hủy, 3=đã kích hoạt, 4=invalid
                # CHỈ state=1 mới là trigger đang active thực sự
                active_leftover = [
                    t for t in leftover
                    if t.get("state") == 1 and t.get("symbol") == symbol
                ]
                if not active_leftover:
                    break
                self.log(f"Còn {len(active_leftover)} trigger active — hủy lại lần {_check + 1}", "WARN")
                self.api.cancel_all_trigger_orders(symbol)
                time.sleep(0.5)
            except Exception as e:
                self.log(f"Lỗi verify triggers: {e}", "WARN")
                break
        else:
            # Hết 3 retry mà vẫn còn → ABORT mở lệnh để an toàn
            self.log("KHÔNG HỦY ĐƯỢC TRIGGERS CŨ — HỦY MỞ LỆNH ĐỂ TRÁNH VỊ THẾ NGOÀI Ý MUỐN", "ERROR")
            return

        vol = self.calculate_volume(signal.entry_price)
        tp = self.round_price(signal.take_profit)
        sl = self.round_price(signal.stop_loss)

        # Tính TP1 = 50% khoảng cách đến TP
        if signal.side == "LONG":
            tp1 = self.round_price(signal.entry_price + (signal.take_profit - signal.entry_price) * 0.5)
        else:
            tp1 = self.round_price(signal.entry_price - (signal.entry_price - signal.take_profit) * 0.5)

        # Tính half volume
        vol_unit = 1.0
        if self._contract_detail:
            vol_unit = float(self._contract_detail.get("volUnit", 1))
        raw_vol_num = float(vol)
        half_vol_num = max(vol_unit, round(raw_vol_num / 2 / vol_unit) * vol_unit)
        # Đảm bảo tổng 2 nửa = vol gốc
        other_half_num = raw_vol_num - half_vol_num
        if other_half_num < vol_unit:
            # Vol quá nhỏ để chia đôi → tăng lên gấp đôi
            raw_vol_num = vol_unit * 2
            half_vol_num = vol_unit
            other_half_num = vol_unit
            vol = str(int(raw_vol_num))

        half_vol = str(int(half_vol_num)) if half_vol_num == int(half_vol_num) else str(half_vol_num)

        self.log(f"Vào lệnh {signal.side} | Entry: {signal.entry_price:.2f} | "
                 f"TP1: {tp1} | TP2: {tp} | SL: {sl} | Vol: {vol} (half: {half_vol})")

        # Set leverage
        self.api.set_leverage(symbol, leverage, open_type)

        # Place order
        if signal.side == "LONG":
            result = self.api.open_long(symbol, vol, leverage, open_type)
        else:
            result = self.api.open_short(symbol, vol, leverage, open_type)

        if result.get("success"):
            self.log(f"Đã mở {signal.side} thành công!", "SUCCESS")
            self.log_trade(
                action="OPEN", side=signal.side,
                entry=signal.entry_price, tp=signal.take_profit, sl=signal.stop_loss,
                vol=vol, trend=self.current_trend, regime=self.current_regime,
                reason=signal.reason
            )

            # Đặt TP1 + TP2 + SL (retry 1 lần nếu fail)
            tp1_ok = False
            tp2_ok = False
            sl_ok = False
            tpsl = {}
            for attempt in range(2):
                if attempt > 0:
                    self.log(f"Retry đặt TP/SL lần {attempt + 1}...", "WARN")
                    time.sleep(1)

                tpsl = self.api.place_dual_tp_sl(
                    symbol, half_vol, vol, tp1, tp, sl, leverage, signal.side, open_type)

                if not tp1_ok:
                    tp1_ok = tpsl.get("tp1", {}).get("success", False) if tpsl.get("tp1") else False
                if not tp2_ok:
                    tp2_ok = tpsl.get("tp2", {}).get("success", False) if tpsl.get("tp2") else False
                if not sl_ok:
                    sl_ok = tpsl.get("sl", {}).get("success", False) if tpsl.get("sl") else False

                if tp1_ok and tp2_ok and sl_ok:
                    break

            if tp1_ok:
                self.log(f"TP1 đặt tại {tp1} ({half_vol} lot)")
            else:
                self.log(f"Lỗi TP1: {tpsl.get('tp1', {}).get('message', 'N/A')}", "ERROR")
            if tp2_ok:
                self.log(f"TP2 đặt tại {tp} ({half_vol} lot)")
            else:
                self.log(f"Lỗi TP2: {tpsl.get('tp2', {}).get('message', 'N/A')}", "ERROR")
            if sl_ok:
                self.log(f"SL đặt tại {sl} ({vol} lot)")
            else:
                self.log(f"Lỗi SL: {tpsl.get('sl', {}).get('message', 'N/A')}", "ERROR")

            # SL fail → đóng lệnh ngay (vị thế không có SL = không được phép)
            if not sl_ok:
                self.log(f"SL FAIL (TP1={tp1_ok} TP2={tp2_ok}) — ĐÓNG LỆNH NGAY ĐỂ BẢO VỆ!", "ERROR")
                try:
                    if signal.side == "LONG":
                        self.api.close_long(symbol, vol, leverage, open_type)
                    else:
                        self.api.close_short(symbol, vol, leverage, open_type)
                    self.log("Đã đóng lệnh an toàn", "SUCCESS")
                except Exception as e:
                    self.log(f"LỖI đóng lệnh bảo vệ: {e}", "ERROR")
                return

            # TP1 hoặc TP2 fail nhưng SL OK → vẫn chạy, cảnh báo (SL vẫn bảo vệ)
            if not tp1_ok or not tp2_ok:
                self.log(f"⚠️ TP1={tp1_ok} TP2={tp2_ok} SL={sl_ok} — SL vẫn bảo vệ, tiếp tục", "WARN")

            self.last_trade_time = time.time()
            self._partial_tp_done = False
            self._active_signal = signal
            self._entry_vol = vol
            self._half_vol = half_vol
        else:
            self.log(f"Lỗi mở lệnh: {result.get('message', 'Unknown')}", "ERROR")

    # ─── Main cycle ──────────────────────────────────────────

    def run_cycle(self):
        try:
            trend_tf = self.config.get("trend_timeframe", "15m")
            entry_tf = self.config.get("entry_timeframe", "1m")
            now = time.time()

            # 1. Fetch trend data (mỗi 10s)
            if now - self._last_trend_fetch >= self._trend_fetch_interval:
                # HMM cần nhiều bars để train + retrain, luôn fetch đủ lookback
                use_hmm = self.config.get("use_hmm_regime", False)
                trend_limit = self.config.get("hmm_lookback", 500) if use_hmm else 50
                trend_df = self.fetch_data(trend_tf, trend_limit)
                if trend_df is not None and len(trend_df) >= 21:
                    self.trend_data = trend_df
                    trend = detect_trend(
                        trend_df,
                        min_ema_spread=self.config.get("min_ema_spread", 0.15),
                        min_adx=self.config.get("min_adx", 20)
                    )
                    self.current_trend = trend
                    self._last_trend_fetch = now

                    # HMM Regime Detection (on 15m data)
                    if self.config.get("use_hmm_regime", False):
                        if self._regime_detector is None:
                            self._regime_detector = RegimeDetector(
                                n_states=self.config.get("hmm_n_states", 3),
                                lookback=self.config.get("hmm_lookback", 500),
                                retrain_interval=self.config.get("hmm_retrain_bars", 100)
                            )
                        self.current_regime = self._regime_detector.fit_predict(trend_df)
                    else:
                        self.current_regime = "N/A"

                    # Console log trend
                    t15 = trend_df.iloc[-1]
                    print(f"\n{'─'*60}")
                    print(f"[15m TREND] {trend} | Regime: {self.current_regime} | Close: {t15['close']:.2f} | "
                          f"EMA5: {t15.get('ema_fast', 0):.2f} | EMA10: {t15.get('ema_mid', 0):.2f} | "
                          f"EMA20: {t15.get('ema_slow', 0):.2f} | ADX: {t15.get('adx', 0):.1f}")
                else:
                    self.log(f"Không đủ dữ liệu {trend_tf}", "WARN")
                    return

            if self.trend_data is None:
                return

            trend = self.current_trend

            # 2. Fetch entry data
            entry_df = self.fetch_data(entry_tf, 60)
            if entry_df is None or len(entry_df) < 21:
                self.log(f"Không đủ dữ liệu {entry_tf}", "WARN")
                return

            self.entry_data = entry_df
            last = entry_df.iloc[-1]
            self.current_price = last['close']

            self.indicator_values = {
                "EMA5": last.get('ema_fast'),
                "EMA10": last.get('ema_mid'),
                "EMA20": last.get('ema_slow'),
                "BB Upper": last.get('bb_upper'),
                "BB Middle": last.get('bb_middle'),
                "BB Lower": last.get('bb_lower'),
                "BB Width": last.get('bb_width'),
                "MACD Hist": last.get('macd_hist'),
                "ADX": last.get('adx'),
                "RSI": last.get('rsi'),
                "Vol/MA": f"{last.get('volume', 0):.0f}/{last.get('vol_ma', 0):.0f}" if pd.notna(last.get('vol_ma')) else "N/A",
                "Pin Bar": last.get('pin_bar'),
                "Engulfing": last.get('engulfing'),
            }

            # Console log entry analysis
            from datetime import datetime as _dt
            ts_str = _dt.now().strftime("%H:%M:%S")
            rsi5_val = last.get('rsi5', last.get('rsi', 0))
            willr_val = last.get('willr', 0)
            stoch_k = last.get('stoch_k', 0)
            stoch_d = last.get('stoch_d', 0)
            atr_pct = last.get('atr_pct', 0)
            bb_w = last.get('bb_width', 0)
            print(f"[{ts_str}] [1m] Price: {last['close']:.2f} | Trend: {trend} | "
                  f"RSI5: {rsi5_val:.1f} | WillR: {willr_val:.1f} | "
                  f"Stoch: {stoch_k:.1f}/{stoch_d:.1f} | ATR%: {atr_pct:.3f} | "
                  f"BB_W: {bb_w:.4f} | "
                  f"EMA: {last.get('ema_fast',0):.2f}/{last.get('ema_mid',0):.2f}/{last.get('ema_slow',0):.2f} | "
                  f"BB: {last.get('bb_lower',0):.2f}-{last.get('bb_upper',0):.2f}")

            # 3. Balance & positions
            symbol_name = self.config.get("symbol", "XAUT_USDT")
            now_has_position = False
            position_fetch_ok = False
            try:
                self.balance = self.api.get_balance()
                self.positions = self.api.get_positions()
                position_fetch_ok = True
                now_has_position = any(p.get("symbol") == symbol_name for p in self.positions)
            except Exception as e:
                self.log(f"Lỗi fetch positions: {e} — giữ nguyên trạng thái cũ", "WARN")
                # API lỗi tạm → giữ trạng thái cũ, KHÔNG thay đổi
                now_has_position = self._had_position

            # Phát hiện lệnh vừa đóng → hủy trigger còn lại + chờ hết nến 1m
            # CHỈ xử lý khi fetch positions thành công (tránh false detection do API lỗi)
            current_candle_ts = int(last['time'])

            # ORPHAN POSITION DETECTION: vị thế tồn tại nhưng bot không có active_signal
            # (do trigger mồ côi mở lệnh, hoặc bot restart giữa lệnh) → đóng ngay
            if now_has_position and position_fetch_ok and self._active_signal is None:
                self.log("⚠️ PHÁT HIỆN VỊ THẾ MỒ CÔI (không có active_signal) — ĐÓNG NGAY!", "ERROR")
                try:
                    orphan_pos = next((p for p in self.positions if p.get("symbol") == symbol_name), None)
                    if orphan_pos:
                        orphan_vol = str(int(float(orphan_pos.get("holdVol", 0))))
                        pos_type = orphan_pos.get("positionType", 0)  # 1=LONG, 2=SHORT
                        leverage = int(orphan_pos.get("leverage", self.config.get("leverage", 10)))
                        open_type = int(orphan_pos.get("openType", 1))

                        # Hủy sạch triggers trước khi đóng
                        try:
                            self.api.cancel_all_trigger_orders(symbol_name)
                        except Exception:
                            pass

                        if pos_type == 1:
                            cr = self.api.close_long(symbol_name, orphan_vol, leverage, open_type)
                        elif pos_type == 2:
                            cr = self.api.close_short(symbol_name, orphan_vol, leverage, open_type)
                        else:
                            cr = {"success": False, "message": f"Unknown positionType={pos_type}"}

                        if cr.get("success"):
                            self.log(f"Đã đóng vị thế mồ côi vol={orphan_vol}", "SUCCESS")
                            self._had_position = False
                            self.last_trade_time = time.time()
                        else:
                            self.log(f"Đóng vị thế mồ côi FAIL: {cr.get('message','N/A')}", "ERROR")
                except Exception as e:
                    self.log(f"Lỗi đóng vị thế mồ côi: {e}", "ERROR")
                return  # Thoát cycle ngay, không tiếp tục

            if self._had_position and not now_has_position and position_fetch_ok:
                self._wait_for_candle_ts = current_candle_ts
                if self._active_signal:
                    self.log_trade(
                        action="CLOSE", side=self._active_signal.side,
                        entry=self._active_signal.entry_price,
                        tp=self._active_signal.take_profit,
                        sl=self._active_signal.stop_loss,
                        vol=self._entry_vol, trend=self.current_trend,
                        regime=self.current_regime,
                        close_price=self.current_price,
                        close_reason="TP/SL_HIT",
                        reason=self._active_signal.reason
                    )
                self._partial_tp_done = False
                self._active_signal = None
                self.last_trade_time = time.time()  # Cooldown sau khi SL/TP hit
                self.log("Lệnh vừa đóng — hủy trigger orders còn lại", "INFO")
                try:
                    self.api.cancel_all_trigger_orders(symbol_name)
                except:
                    pass
                self.log("Chờ hết nến 1m hiện tại trước khi tìm tín hiệu mới", "INFO")
            # Chỉ cập nhật _had_position khi fetch thành công
            if position_fetch_ok:
                self._had_position = now_has_position

            # 3.5 Trend Exit: đóng lệnh khi 15m trend → NEUTRAL
            if now_has_position and position_fetch_ok and self._active_signal and self.config.get("use_trend_exit", False):
                expected_trend = "BULLISH" if self._active_signal.side == "LONG" else "BEARISH"
                if trend != expected_trend:
                    self.log(f"⚠️ Trend 15m đổi: {expected_trend} → {trend} — ĐÓNG LỆNH", "WARN")
                    try:
                        remain_vol = self._half_vol if self._partial_tp_done and self._half_vol else self._entry_vol

                        leverage = self.config.get("leverage", 10)
                        open_type = 1 if self.config.get("margin_type") == "isolated" else 2
                        if self._active_signal.side == "LONG":
                            close_result = self.api.close_long(symbol_name, remain_vol, leverage, open_type)
                        else:
                            close_result = self.api.close_short(symbol_name, remain_vol, leverage, open_type)

                        if close_result.get("success"):
                            self.log(f"Đã đóng lệnh do trend exit (vol={remain_vol})", "SUCCESS")
                            self.log_trade(
                                action="CLOSE", side=self._active_signal.side,
                                entry=self._active_signal.entry_price,
                                tp=self._active_signal.take_profit,
                                sl=self._active_signal.stop_loss,
                                vol=remain_vol, trend=trend, regime=self.current_regime,
                                close_price=self.current_price, close_reason="TREND_EXIT",
                                reason=self._active_signal.reason
                            )
                            self.api.cancel_all_trigger_orders(symbol_name)
                            self._partial_tp_done = False
                            self._active_signal = None
                            self.last_trade_time = time.time()
                        else:
                            self.log(f"Lỗi trend exit: {close_result.get('message', 'N/A')} — giữ _active_signal để retry", "ERROR")
                    except Exception as e:
                        self.log(f"Lỗi trend exit: {e}", "ERROR")

            # 3.6 TP1 hit detection: exchange đã đóng nửa đầu → phát hiện qua holdVol
            if now_has_position and position_fetch_ok and not self._partial_tp_done and self._active_signal and self._half_vol:
                sig = self._active_signal
                current_pos = next((p for p in self.positions if p.get("symbol") == symbol_name), None)
                if current_pos:
                    vol_unit = 1.0
                    if self._contract_detail:
                        vol_unit = float(self._contract_detail.get("volUnit", 1))
                    hold_vol = float(current_pos.get("holdVol", float(self._entry_vol)))
                    half_vol_num = float(self._half_vol)

                    # TP1 đã khớp khi holdVol giảm xuống còn ≈ half_vol
                    if hold_vol <= half_vol_num + vol_unit:
                        self.log(f"TP1 đã khớp! holdVol={hold_vol} (half={half_vol_num}) — hủy triggers + đặt TP2+SL mới", "SUCCESS")
                        try:
                            # Hủy toàn bộ triggers cũ (SL full_vol + TP2 cũ)
                            self.api.cancel_all_trigger_orders(symbol_name)

                            # Đặt lại TP2 + SL mới tại entry cho nửa còn lại
                            leverage = self.config.get("leverage", 10)
                            open_type = 1 if self.config.get("margin_type") == "isolated" else 2

                            # RE-CHECK volume thực tế từ exchange (không tin self._half_vol)
                            # Fetch lại positions để có số mới nhất sau khi TP1 khớp
                            try:
                                fresh_positions = self.api.get_positions()
                                fresh_pos = next((p for p in fresh_positions if p.get("symbol") == symbol_name), None)
                                if fresh_pos:
                                    actual_remain = float(fresh_pos.get("holdVol", hold_vol))
                                else:
                                    actual_remain = hold_vol
                            except Exception:
                                actual_remain = hold_vol

                            # Round về vol_unit
                            actual_vol_num = max(vol_unit, round(actual_remain / vol_unit) * vol_unit)
                            half_vol_str = str(int(actual_vol_num)) if actual_vol_num == int(actual_vol_num) else str(actual_vol_num)
                            self.log(f"Vol còn thực tế: {half_vol_str} (đã re-check từ exchange)", "INFO")

                            new_tp = self.round_price(sig.take_profit)
                            new_sl = self.round_price(sig.entry_price)

                            tp_ok = False
                            sl_ok = False
                            tpsl = {}
                            for attempt in range(2):
                                if attempt > 0:
                                    self.log(f"Retry đặt TP2/SL mới lần {attempt + 1}...", "WARN")
                                    time.sleep(1)
                                tpsl = self.api.place_tp_sl(symbol_name, half_vol_str, new_tp, new_sl, leverage, sig.side, open_type)
                                if not tp_ok:
                                    tp_ok = tpsl.get("tp", {}).get("success", False) if tpsl.get("tp") else False
                                if not sl_ok:
                                    sl_ok = tpsl.get("sl", {}).get("success", False) if tpsl.get("sl") else False
                                if tp_ok and sl_ok:
                                    break

                            if tp_ok and sl_ok:
                                self.log(f"TP2 tại {new_tp} | SL breakeven tại {new_sl} | Vol còn: {half_vol_str}", "INFO")
                                self._partial_tp_done = True
                            else:
                                self.log(f"TP2/SL mới fail (TP:{tp_ok} SL:{sl_ok}) — ĐÓNG NỬA CÒN LẠI ĐỂ BẢO VỆ!", "ERROR")
                                close_ok = False
                                try:
                                    if sig.side == "LONG":
                                        cr = self.api.close_long(symbol_name, half_vol_str, leverage, open_type)
                                    else:
                                        cr = self.api.close_short(symbol_name, half_vol_str, leverage, open_type)
                                    close_ok = cr.get("success", False)
                                    if close_ok:
                                        self.log(f"Đã đóng nốt {half_vol_str} vol an toàn", "SUCCESS")
                                        self._partial_tp_done = True
                                    else:
                                        self.log(f"Đóng bảo vệ fail: {cr.get('message','N/A')} — sẽ retry cycle sau", "ERROR")
                                except Exception as ce:
                                    self.log(f"LỖI đóng bảo vệ: {ce} — sẽ retry cycle sau", "ERROR")
                                # KHÔNG set _partial_tp_done = True nếu close fail → retry cycle sau
                        except Exception as e:
                            self.log(f"Lỗi xử lý TP1 hit: {e}", "ERROR")

            # 3.7 Trigger order verification: kiểm tra liên tục có trigger orders cho vị thế
            if now_has_position and position_fetch_ok and self._active_signal:
                try:
                    existing_triggers = self.api.get_trigger_orders(symbol_name)
                    if not existing_triggers:
                        sig = self._active_signal
                        self.log("⚠️ Vị thế KHÔNG CÓ trigger orders! Đặt lại TP/SL...", "ERROR")

                        leverage = self.config.get("leverage", 10)
                        open_type = 1 if self.config.get("margin_type") == "isolated" else 2

                        current_pos = next((p for p in self.positions if p.get("symbol") == symbol_name), None)
                        if current_pos:
                            remain_vol = str(int(float(current_pos.get("holdVol", float(self._entry_vol)))))

                            if self._partial_tp_done:
                                # Sau TP1: đặt TP2 + SL breakeven
                                new_tp = self.round_price(sig.take_profit)
                                new_sl = self.round_price(sig.entry_price)
                            else:
                                # Chưa TP1: đặt lại TP + SL gốc
                                new_tp = self.round_price(sig.take_profit)
                                new_sl = self.round_price(sig.stop_loss)

                            tpsl = self.api.place_tp_sl(
                                symbol_name, remain_vol, new_tp, new_sl,
                                leverage, sig.side, open_type)

                            tp_ok = tpsl.get("tp", {}).get("success", False) if tpsl.get("tp") else False
                            sl_ok = tpsl.get("sl", {}).get("success", False) if tpsl.get("sl") else False

                            if tp_ok and sl_ok:
                                self.log(f"✅ Đã đặt lại TP={new_tp} SL={new_sl} vol={remain_vol}", "SUCCESS")
                            else:
                                self.log(f"Đặt lại TP/SL fail (TP:{tp_ok} SL:{sl_ok}) — ĐÓNG VỊ THẾ BẢO VỆ!", "ERROR")
                                try:
                                    if sig.side == "LONG":
                                        self.api.close_long(symbol_name, remain_vol, leverage, open_type)
                                    else:
                                        self.api.close_short(symbol_name, remain_vol, leverage, open_type)
                                    self.log(f"Đã đóng vị thế bảo vệ vol={remain_vol}", "SUCCESS")
                                except Exception as ce:
                                    self.log(f"LỖI đóng bảo vệ: {ce}", "ERROR")
                except Exception as e:
                    self.log(f"Lỗi verify triggers: {e}", "WARN")

            # 4. Cooldown check
            cooldown = self.config.get("cooldown", 60)
            if time.time() - self.last_trade_time < cooldown:
                self.current_signal = f"Cooldown... ({trend})"
                return

            # 4.5 Chờ hết nến 1m sau khi đóng lệnh
            if self._wait_for_candle_ts > 0:
                if current_candle_ts <= self._wait_for_candle_ts:
                    self.current_signal = f"Chờ hết nến 1m... (Trend: {trend})"
                    return
                else:
                    self._wait_for_candle_ts = 0  # Nến mới đã mở, reset

            # Đang có vị thế → không vào lệnh mới
            if now_has_position:
                self.current_signal = f"Đang có vị thế... (Trend: {trend})"
                return

            # 5.5 HMM Regime gate: adjust confluence during unfavorable regimes
            hmm_confluence_boost = 0
            if self.config.get("use_hmm_regime", False):
                if self.current_regime == "RANGING":
                    pass  # Variant F: cho RANGING qua bình thường
                elif self.current_regime == "VOLATILE":
                    hmm_confluence_boost = 1  # Soft: require +1 confluence

            # 5. Session filter: skip bad hours
            skip_hours = self.config.get("skip_hours", [])
            if self.config.get("use_session_filter", False) and skip_hours:
                current_hour = datetime.now().hour
                if current_hour in skip_hours:
                    self.current_signal = f"Skip giờ {current_hour}:00 (Trend: {trend})"
                    return

            # 5.1 Weekend filter: skip T7 03:00 → T2 07:00 (giờ Việt Nam)
            if self.config.get("skip_weekend", False):
                now = datetime.now()
                wd = now.weekday()  # 0=T2 ... 4=T6, 5=T7, 6=CN
                h = now.hour
                is_weekend = (
                    (wd == 5 and h >= self.config.get("skip_weekend_start_hour", 3)) or  # T7 từ 3h
                    (wd == 6) or                                                            # CN cả ngày
                    (wd == 0 and h < self.config.get("skip_weekend_end_hour", 7))          # T2 trước 7h
                )
                if is_weekend:
                    day_name = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"][wd]
                    self.current_signal = f"Skip cuối tuần: {day_name} {h:02d}:00 (Trend: {trend})"
                    return

            # 5.8 OB/OS blocker on 15m: RSI14 + Stoch combo
            if self.config.get("use_ob_os_blocker", False) and self.trend_data is not None and len(self.trend_data) > 0:
                t15_last = self.trend_data.iloc[-1]
                rsi14_15m = t15_last.get('rsi', float('nan'))
                stoch_k_15m = t15_last.get('stoch_k', float('nan'))
                ob_rsi = self.config.get("ob_rsi14_threshold", 85)
                os_rsi = self.config.get("os_rsi14_threshold", 15)
                ob_stoch = self.config.get("ob_stoch_threshold", 80)
                os_stoch = self.config.get("os_stoch_threshold", 20)
                if pd.notna(rsi14_15m) and pd.notna(stoch_k_15m):
                    if trend == "BULLISH" and rsi14_15m > ob_rsi and stoch_k_15m > ob_stoch:
                        self.current_signal = f"OB block: RSI14={rsi14_15m:.1f} Stoch={stoch_k_15m:.1f} (Trend: {trend})"
                        self.log(f"OB/OS blocker: LONG blocked — 15m RSI14={rsi14_15m:.1f}>{ob_rsi}, Stoch={stoch_k_15m:.1f}>{ob_stoch}", "WARN")
                        return
                    if trend == "BEARISH" and rsi14_15m < os_rsi and stoch_k_15m < os_stoch:
                        self.current_signal = f"OS block: RSI14={rsi14_15m:.1f} Stoch={stoch_k_15m:.1f} (Trend: {trend})"
                        self.log(f"OB/OS blocker: SHORT blocked — 15m RSI14={rsi14_15m:.1f}<{os_rsi}, Stoch={stoch_k_15m:.1f}<{os_stoch}", "WARN")
                        return

            # 5.9 EMA5 15m direction: LONG chỉ khi EMA5 đang tăng, SHORT chỉ khi đang giảm
            if self.config.get("use_ema5_direction", False) and self.trend_data is not None and len(self.trend_data) >= 2:
                ema5_now = self.trend_data.iloc[-1].get('ema_fast', float('nan'))
                ema5_prev = self.trend_data.iloc[-2].get('ema_fast', float('nan'))
                if pd.notna(ema5_now) and pd.notna(ema5_prev):
                    if trend == "BULLISH" and ema5_now <= ema5_prev:
                        self.current_signal = f"EMA5↓ block: {ema5_now:.2f}≤{ema5_prev:.2f} (Trend: {trend})"
                        return
                    if trend == "BEARISH" and ema5_now >= ema5_prev:
                        self.current_signal = f"EMA5↑ block: {ema5_now:.2f}≥{ema5_prev:.2f} (Trend: {trend})"
                        return

            # 6. Detect entry signal
            signal = detect_entry(
                entry_df, trend,
                tp_factor=self.config.get("tp_factor", 1.0),
                sl_factor=self.config.get("sl_factor", 0.5),
                min_rr=self.config.get("min_rr_ratio", 1.5),
                use_macd_filter=self.config.get("use_macd_filter", True),
                use_willr_filter=self.config.get("use_willr_filter", True),
                willr_low=self.config.get("willr_low", -85),
                willr_high=self.config.get("willr_high", -15),
                use_atr_filter=self.config.get("use_atr_filter", True),
                use_rsi5_filter=self.config.get("use_rsi5_filter", True),
                rsi5_long_min=self.config.get("rsi5_long_min", 55),
                rsi5_short_max=self.config.get("rsi5_short_max", 45),
                min_atr_pct=self.config.get("min_atr_pct", 0.03),
                min_confluence=self.config.get("min_confluence", 3) + hmm_confluence_boost,
                use_stoch_filter=self.config.get("use_stoch_filter", True),
                min_bb_width=self.config.get("min_bb_width", 0),
            )

            if signal:
                # Guard: xu hướng trend 15m phải cùng chiều lệnh
                if signal.side == "LONG" and trend != "BULLISH":
                    self.log(f"Bỏ LONG: trend 15m = {trend} (cần BULLISH)", "WARN")
                    signal = None
                elif signal.side == "SHORT" and trend != "BEARISH":
                    self.log(f"Bỏ SHORT: trend 15m = {trend} (cần BEARISH)", "WARN")
                    signal = None

            if signal:
                signal.trend_tf = trend_tf
                signal.entry_tf = entry_tf
                self.current_signal = f"{signal.side} | {signal.reason}"
                # Log chi tiết 15m EMA tại thời điểm vào lệnh
                t15 = self.trend_data.iloc[-1] if self.trend_data is not None else None
                if t15 is not None:
                    self.log(f"15m EMA tại entry: EMA5={t15.get('ema_fast',0):.2f} | EMA10={t15.get('ema_mid',0):.2f} | EMA20={t15.get('ema_slow',0):.2f} | Trend={trend} | Regime={self.current_regime}")
                self.log(f"TÍN HIỆU: {signal.side} — {signal.reason}")
                print(f"  >>> SIGNAL: {signal.side} | Entry: {signal.entry_price:.2f} | "
                      f"TP: {signal.take_profit:.2f} | SL: {signal.stop_loss:.2f} | {signal.reason}")
                self.execute_trade(signal)
            else:
                self.current_signal = f"Chờ tín hiệu... (Trend: {trend})"

        except Exception as e:
            self.log(f"Lỗi chu kỳ: {e}", "ERROR")

    # ─── Thread control ──────────────────────────────────────

    def _loop(self):
        self.log("Bot đã khởi động!")
        self.get_contract_info()

        # STARTUP CLEANUP: nếu không có vị thế → hủy sạch triggers mồ côi
        # (tránh trigger cũ tự mở vị thế khi không có bot giám sát)
        try:
            symbol = self.config.get("symbol", "XAUT_USDT")
            positions = self.api.get_positions()
            has_pos = any(p.get("symbol") == symbol for p in positions)
            if not has_pos:
                triggers = self.api.get_trigger_orders(symbol)
                active = [t for t in triggers if t.get("state") == 1 and t.get("symbol") == symbol]
                if active:
                    self.log(f"Startup cleanup: phát hiện {len(active)} trigger mồ côi — hủy sạch", "WARN")
                    self.api.cancel_all_trigger_orders(symbol)
            else:
                self.log(f"Startup: phát hiện vị thế đang mở trên {symbol} — sẽ theo dõi", "INFO")
                self._had_position = True
        except Exception as e:
            self.log(f"Lỗi startup cleanup: {e}", "WARN")

        while self.running:
            self.run_cycle()
            # Entry cycle = 3s, trend cycle tự quản lý bên trong run_cycle
            for _ in range(int(self._entry_fetch_interval)):
                if not self.running:
                    break
                time.sleep(1)

        self.log("Bot đã dừng.")

    def start(self):
        if self.running:
            return False, "Bot đang chạy"

        if not self.config.get("u_id"):
            return False, "Thiếu u_id — cấu hình API trước"

        self.init_api()

        if not self.api.test_connection():
            return False, "Không thể kết nối MEXC"

        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True, "OK"

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)
        self.current_signal = "Bot đã dừng"
