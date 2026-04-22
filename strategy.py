"""
Trading Strategy: Dual-timeframe EMA + Bollinger Bands + MACD + ADX + RSI + Candle
- Higher timeframe: detect trend via EMA5 > EMA10 > EMA20 + ADX strength
- Lower timeframe:  find entry via BB bounce + EMA + MACD/RSI/Candle confirmation
"""

from dataclasses import dataclass
from typing import Optional
import pandas as pd


@dataclass
class Signal:
    side: str           # "LONG" or "SHORT"
    entry_price: float
    stop_loss: float
    take_profit: float
    reason: str
    trend_tf: str = ""
    entry_tf: str = ""
    score: int = 0      # Confluence score (số bộ lọc đồng thuận)


def detect_trend(df: pd.DataFrame, min_ema_spread: float = 0.15,
                 min_adx: float = 20.0) -> str:
    """Detect trend direction from higher-timeframe indicator data.
    min_ema_spread: minimum EMA5-EMA20 gap as ratio of BB width.
    min_adx: minimum ADX value to confirm trend strength (0 = disabled).
    If EMAs are too close on the trend TF → return NEUTRAL.
    """
    if df is None or len(df) < 2:
        return "NEUTRAL"

    last = df.iloc[-1]
    if pd.isna(last['ema_fast']) or pd.isna(last['ema_mid']) or pd.isna(last['ema_slow']):
        return "NEUTRAL"

    ema_f = last['ema_fast']
    ema_m = last['ema_mid']
    ema_s = last['ema_slow']

    # ADX filter: skip if trend too weak
    if min_adx > 0 and 'adx' in last.index and pd.notna(last['adx']):
        if last['adx'] < min_adx:
            return "NEUTRAL"  # Trend quá yếu theo ADX

    # EMA spread filter: skip if EMAs too close (sideway on trend TF)
    bb_range = last.get('bb_upper', 0) - last.get('bb_lower', 0)
    if bb_range > 0 and min_ema_spread > 0:
        ema_spread = abs(ema_f - ema_s)
        if ema_spread / bb_range < min_ema_spread:
            return "NEUTRAL"  # EMAs quá sát nhau trên TF xu hướng

    if ema_f > ema_m > ema_s:
        return "BULLISH"
    elif ema_f < ema_m < ema_s:
        return "BEARISH"
    return "NEUTRAL"


def detect_entry(df: pd.DataFrame, trend: str,
                 tp_factor: float = 1.0, sl_factor: float = 0.5,
                 min_rr: float = 1.5,
                 min_ema_spread_entry: float = 0.08,
                 min_bb_width: float = 0,
                 use_macd_filter: bool = True,
                 use_willr_filter: bool = True,
                 use_atr_filter: bool = True,
                 require_entry_ema_align: bool = True,
                 use_rsi5_filter: bool = True,
                 rsi5_long_min: float = 55.0,
                 rsi5_short_max: float = 45.0,
                 min_atr_pct: float = 0.03,
                 min_confluence: int = 3,
                 willr_low: float = -85,
                 willr_high: float = -15,
                 use_stoch_filter: bool = True,
                 require_ema_1m_strict: bool = False) -> Optional[Signal]:
    """Detect entry signal from lower-timeframe data given a known trend.

    Filters (confluence):
    - MACD: histogram cùng chiều trend
    - RSI5: LONG chỉ khi RSI(5) > 55, SHORT chỉ khi RSI(5) < 45
    - Williams %R: không ở vùng cực đoan (-80 < WR < -20)
    - ATR: volatility đủ lớn (atr_pct > min_atr_pct)
    - EMA Align: EMA trên entry TF cũng xếp hàng cùng chiều trend
    - Stoch K/D: K > D cho LONG, K < D cho SHORT (hard blocker)
    - min_confluence: số bộ lọc phụ tối thiểu phải đồng thuận
    """
    if df is None or len(df) < 3 or trend == "NEUTRAL":
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]

    # Skip if indicators not yet computed
    needed = ['ema_fast', 'ema_mid', 'ema_slow', 'bb_upper', 'bb_lower', 'bb_middle', 'bb_width']
    if any(pd.isna(last[c]) for c in needed):
        return None

    close = last['close']
    bb_upper = last['bb_upper']
    bb_lower = last['bb_lower']
    bb_width = last['bb_width']
    bb_range = bb_upper - bb_lower

    if bb_range <= 0:
        return None

    bb_position = (close - bb_lower) / bb_range  # 0 = lower BB, 1 = upper BB

    # ─── MACD Filter ─────────────────────────────────────────
    def _check_macd_filter(side: str) -> bool:
        """MACD histogram cùng chiều trend + MACD line vị trí đúng."""
        if not use_macd_filter:
            return False
        if 'macd_hist' not in last.index or pd.isna(last['macd_hist']):
            return False
        if 'macd_hist' not in prev.index or pd.isna(prev['macd_hist']):
            return False
        hist = last['macd_hist']
        prev_hist = prev['macd_hist']
        # Thêm check MACD line vs signal line
        macd_val = last.get('macd', float('nan'))
        macd_sig = last.get('macd_signal', float('nan'))
        has_macd_line = pd.notna(macd_val) and pd.notna(macd_sig)
        if side == "LONG":
            hist_ok = hist > prev_hist  # Histogram tăng
            line_ok = has_macd_line and macd_val > macd_sig  # MACD > Signal
            return hist_ok or line_ok  # Một trong hai đủ
        else:
            hist_ok = hist < prev_hist  # Histogram giảm
            line_ok = has_macd_line and macd_val < macd_sig  # MACD < Signal
            return hist_ok or line_ok


    # ─── Williams %R Filter ───────────────────────────────────
    def _check_willr_filter(side: str) -> bool:
        """Williams %R không ở vùng cực đoan: -80 < WR < -20."""
        if not use_willr_filter:
            return False
        willr = last.get('willr', float('nan'))
        if pd.isna(willr):
            return False
        return willr_low < willr < willr_high

    # ─── ATR Volatility Filter ────────────────────────────────
    def _check_atr_filter() -> bool:
        """ATR % > ngưỡng — chỉ vào lệnh khi volatility đủ."""
        if not use_atr_filter:
            return False
        atr_pct = last.get('atr_pct', float('nan'))
        if pd.isna(atr_pct):
            return False
        return atr_pct > min_atr_pct

    # ─── RSI5 Filter (gold-optimized) ────────────────────────
    def _check_rsi5(side: str) -> bool:
        """RSI(5) — LONG >55, SHORT <45. Hiệu quả nhất cho gold 1m."""
        if not use_rsi5_filter:
            return False
        rsi5 = last.get('rsi5', float('nan'))
        if pd.isna(rsi5):
            return False
        if side == "LONG":
            return rsi5 > rsi5_long_min
        else:
            return rsi5 < rsi5_short_max

    # ─── Stochastic K/D Filter (hard blocker) ─────────────────
    def _check_stoch_filter(side: str) -> bool:
        """Stoch K/D aligned: LONG cần K > D, SHORT cần K < D."""
        if not use_stoch_filter:
            return True  # Disabled → cho qua
        stoch_k = last.get('stoch_k', float('nan'))
        stoch_d = last.get('stoch_d', float('nan'))
        if pd.isna(stoch_k) or pd.isna(stoch_d):
            return True  # Chưa đủ data → cho qua
        if side == "LONG":
            return stoch_k > stoch_d
        else:
            return stoch_k < stoch_d

    # ─── Close Momentum Check ────────────────────────────────
    def _check_close_momentum(side: str) -> bool:
        """2 trong 3 nến gần nhất close cùng chiều trend → momentum rõ."""
        if len(df) < 4:
            return False
        count = 0
        for k in range(-3, 0):
            if abs(k) >= len(df):
                continue
            bar_k = df.iloc[k]
            if side == "LONG" and bar_k['close'] > bar_k['open']:
                count += 1
            elif side == "SHORT" and bar_k['close'] < bar_k['open']:
                count += 1
        return count >= 2

    # ─── BB Width minimum check ──────────────────────────────
    if min_bb_width > 0 and bb_width < min_bb_width:
        return None  # BB quá hẹp (squeeze/sideway) → skip

    # ─── BB Expanding Check ─────────────────────────────────
    # BB width tăng so với nến trước → BB bắt đầu mở rộng
    def _is_bb_expanding() -> bool:
        if len(df) < 3:
            return False
        bw_now = last['bb_width']
        bw_prev1 = df.iloc[-2]['bb_width']
        bw_prev2 = df.iloc[-3]['bb_width']
        if pd.isna(bw_prev1) or pd.isna(bw_prev2):
            return False
        # BB width tăng liên tiếp 2 nến gần nhất
        return bw_now > bw_prev1 and bw_prev1 > bw_prev2

    # ─── LONG ────────────────────────────────────────────────
    if trend == "BULLISH":
        # Nến trước phải xanh (không vào LONG khi nến trước đỏ)
        if prev['close'] <= prev['open']:
            return None

        # Bắt buộc: EMA5 > EMA10 > EMA20 trên M1
        if not (last['ema_fast'] > last['ema_mid'] > last['ema_slow']):
            return None

        # BB phải đang mở rộng (không đi ngang hoặc thu hẹp)
        if not _is_bb_expanding():
            return None

        # Nến phải đi theo hướng EMA (bullish candle)
        if close <= last['open']:
            return None
        # Price phải trên EMA5 và EMA10
        if close <= last['ema_fast'] or close <= last['ema_mid']:
            return None

        # Đếm confluence score
        score = 1  # Base: BB expanding + EMA aligned
        confirmations = ["BB↑expand", "EMA5>10>20"]

        if _check_macd_filter("LONG"):
            score += 1
            confirmations.append("MACD↑")

        if _check_rsi5("LONG"):
            score += 1
            confirmations.append(f"RSI5={last.get('rsi5',0):.0f}")

        if _check_willr_filter("LONG"):
            score += 1
            confirmations.append(f"WillR={last.get('willr',0):.0f}")

        if _check_atr_filter():
            score += 1
            confirmations.append(f"ATR={last.get('atr_pct',0):.3f}%")

        if _check_close_momentum("LONG"):
            score += 1
            confirmations.append("Mom✓")

        if score < min_confluence:
            return None  # Không đủ tín hiệu đồng thuận

        # Stoch K/D hard blocker
        if not _check_stoch_filter("LONG"):
            return None

        # SL/TP dựa trên EMA10
        ema10 = last['ema_mid']
        atr_val = last.get('atr_pct', float('nan'))
        buffer = close * atr_val / 100 if pd.notna(atr_val) and atr_val > 0 else bb_width * 0.1
        sl = ema10 - buffer
        # Đảm bảo SL không quá gần entry
        if close - sl < bb_width * 0.1:
            sl = close - bb_width * 0.1
        # TP = entry + risk * tp_factor (tp_factor là R:R multiplier)
        risk = close - sl
        tp = close + risk * tp_factor

        reward = tp - close
        if risk > 0 and reward / risk >= min_rr:
            reason = _build_reason("LONG", confirmations, score, bb_position)
            return Signal("LONG", close, round(sl, 4), round(tp, 4), reason, score=score)

    # ─── SHORT ───────────────────────────────────────────────
    elif trend == "BEARISH":
        # Nến trước phải đỏ (không vào SHORT khi nến trước xanh)
        if prev['close'] >= prev['open']:
            return None

        # Bắt buộc: EMA5 < EMA10 < EMA20 trên M1
        if not (last['ema_fast'] < last['ema_mid'] < last['ema_slow']):
            return None

        # BB phải đang mở rộng (không đi ngang hoặc thu hẹp)
        if not _is_bb_expanding():
            return None

        # Nến phải đi theo hướng EMA (bearish candle)
        if close >= last['open']:
            return None
        # Price phải dưới EMA5 và EMA10
        if close >= last['ema_fast'] or close >= last['ema_mid']:
            return None

        # Đếm confluence score
        score = 1  # Base: BB expanding + EMA aligned
        confirmations = ["BB↓expand", "EMA5<10<20"]

        if _check_macd_filter("SHORT"):
            score += 1
            confirmations.append("MACD↓")

        if _check_rsi5("SHORT"):
            score += 1
            confirmations.append(f"RSI5={last.get('rsi5',0):.0f}")

        if _check_willr_filter("SHORT"):
            score += 1
            confirmations.append(f"WillR={last.get('willr',0):.0f}")

        if _check_atr_filter():
            score += 1
            confirmations.append(f"ATR={last.get('atr_pct',0):.3f}%")

        if _check_close_momentum("SHORT"):
            score += 1
            confirmations.append("Mom✓")

        if score < min_confluence:
            return None  # Không đủ tín hiệu đồng thuận

        # Stoch K/D hard blocker
        if not _check_stoch_filter("SHORT"):
            return None

        # SL/TP dựa trên EMA10
        ema10 = last['ema_mid']
        atr_val = last.get('atr_pct', float('nan'))
        buffer = close * atr_val / 100 if pd.notna(atr_val) and atr_val > 0 else bb_width * 0.1
        sl = ema10 + buffer
        # Đảm bảo SL không quá gần entry
        if sl - close < bb_width * 0.1:
            sl = close + bb_width * 0.1
        # TP = entry - risk * tp_factor (tp_factor là R:R multiplier)
        risk = sl - close
        tp = close - risk * tp_factor

        reward = close - tp
        if risk > 0 and reward / risk >= min_rr:
            reason = _build_reason("SHORT", confirmations, score, bb_position)
            return Signal("SHORT", close, round(sl, 4), round(tp, 4), reason, score=score)

    return None


def _build_reason(side, confirmations=None, score=0, bb_pos=0):
    parts = [side]
    parts.append(f"BB pos={bb_pos:.0%}")
    if confirmations:
        parts.extend(confirmations)
    if score > 0:
        parts.append(f"Score={score}")
    return " | ".join(parts)
