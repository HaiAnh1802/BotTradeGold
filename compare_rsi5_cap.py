"""
So sánh 3 kịch bản filter RSI5 cực đoan:
  1. Baseline (không cap)
  2. Cap 90/10: block LONG nếu rsi5 > 90, block SHORT nếu rsi5 < 10
  3. Cap 85/15: block LONG nếu rsi5 > 85, block SHORT nếu rsi5 < 15

Chạy backtest 1 lần (dùng cache data), rồi post-filter trades.
Không đụng vào strategy.py / config.json — chỉ để đánh giá.
"""
import os
import sys
import json
import time
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import (
    load_cache, fetch_klines_batch, save_cache, filter_weekdays,
    run_backtest, analyze_trades,
)
from mexc_api import MexcAPI


SCENARIOS = [
    # (label, long_cap, short_cap)   — cap=None nghĩa là không giới hạn
    ("Baseline (không cap)",         None, None),
    ("Cap 90/10 (cực đoan)",          90.0, 10.0),
    ("Cap 85/15 (khoan dung hơn)",    85.0, 15.0),
]


def apply_rsi5_cap(trades: list, long_cap, short_cap) -> list:
    """Lọc bỏ các lệnh bị chặn bởi cap RSI5."""
    out = []
    for t in trades:
        rsi5 = t.get("rsi5", float("nan"))
        if pd.notna(rsi5):
            if t["side"] == "LONG" and long_cap is not None and rsi5 > long_cap:
                continue  # Bị cap → bỏ
            if t["side"] == "SHORT" and short_cap is not None and rsi5 < short_cap:
                continue
        out.append(t)
    return out


def summarize(label: str, trades: list, baseline_trades: list = None):
    stats = analyze_trades(trades)
    if not stats:
        print(f"\n── {label} ──")
        print("  Không có giao dịch.")
        return

    # Profit factor
    gross_profit = sum(t['pnl_pct'] for t in trades if t['pnl_pct'] > 0)
    gross_loss   = abs(sum(t['pnl_pct'] for t in trades if t['pnl_pct'] < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Số lệnh bị cắt (so với baseline)
    cut_info = ""
    if baseline_trades is not None:
        cut = len(baseline_trades) - len(trades)
        cut_info = f" (cắt {cut} lệnh vs baseline)"

    print(f"\n── {label}{cut_info} ──")
    print(f"  Tổng lệnh      : {stats['total']}   (LONG={stats['long_count']}, SHORT={stats['short_count']})")
    print(f"  Win / Loss     : {stats['wins']} / {stats['losses']}   (WR={stats['winrate']:.1f}%)")
    print(f"  Long WR        : {stats['long_winrate']:.1f}%   |  Short WR: {stats['short_winrate']:.1f}%")
    print(f"  Tổng PnL       : {stats['total_pnl']:+.3f}%   (TB/lệnh {stats['avg_pnl']:+.3f}%)")
    print(f"  TB thắng/thua  : {stats['avg_win']:+.3f}% / {stats['avg_loss']:+.3f}%")
    print(f"  Max DD         : {stats['max_drawdown']:.3f}%   |  Max consec loss: {stats['max_consec_loss']}")
    print(f"  Profit Factor  : {pf:.2f}")
    print(f"  LONG PnL / SHORT PnL: {stats['long_pnl']:+.3f}% / {stats['short_pnl']:+.3f}%")


def inspect_cut_trades(baseline: list, long_cap, short_cap):
    """In chi tiết các lệnh bị cắt bởi cap (để biết bot chặn đúng không)."""
    cut = []
    for t in baseline:
        rsi5 = t.get("rsi5", float("nan"))
        if pd.isna(rsi5):
            continue
        if t["side"] == "LONG" and long_cap is not None and rsi5 > long_cap:
            cut.append(t)
        elif t["side"] == "SHORT" and short_cap is not None and rsi5 < short_cap:
            cut.append(t)
    if not cut:
        print("  (không có lệnh nào bị cắt)")
        return
    wins = sum(1 for t in cut if t['result'] in ('TP', 'HALF_TP'))
    losses = sum(1 for t in cut if t['result'] == 'SL')
    pnl = sum(t['pnl_pct'] for t in cut)
    print(f"  Số lệnh bị cắt: {len(cut)}   (TP/HALF={wins}, SL={losses})   Tổng PnL bỏ qua: {pnl:+.3f}%")
    print(f"  {'Side':>5} {'RSI5':>7} {'Entry time':>14} {'Result':>7} {'PnL%':>8}")
    for t in cut:
        ts = datetime.fromtimestamp(t['entry_time']).strftime('%m/%d %H:%M')
        print(f"  {t['side']:>5} {t['rsi5']:7.1f} {ts:>14} {t['result']:>7} {t['pnl_pct']:+7.3f}%")


def main():
    # Load config
    cfg = {}
    if os.path.exists("config.json"):
        with open("config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

    trend_tf = cfg.get("trend_timeframe", "15m")
    entry_tf = cfg.get("entry_timeframe", "1m")
    symbol   = cfg.get("symbol", "XAUT_USDT")

    print("═" * 64)
    print("  SO SÁNH 3 KỊCH BẢN: RSI5 CAP (cực đoan)")
    print(f"  Symbol: {symbol}  |  Trend TF: {trend_tf}  |  Entry TF: {entry_tf}")
    print("═" * 64)

    # Load/fetch data
    df_trend = load_cache(symbol, trend_tf)
    df_entry = load_cache(symbol, entry_tf)
    if df_trend.empty or df_entry.empty:
        print("\n📡 Chưa có cache, đang fetch từ API...")
        api = MexcAPI(proxy=cfg.get("proxy", ""))
        end_ts = int(time.time())
        start_ts = end_ts - 30 * 86400
        df_trend = fetch_klines_batch(api, symbol, trend_tf, start_ts, end_ts)
        df_entry = fetch_klines_batch(api, symbol, entry_tf, start_ts, end_ts)
        if df_trend.empty or df_entry.empty:
            print("❌ Không lấy được data.")
            sys.exit(1)
        save_cache(df_trend, symbol, trend_tf)
        save_cache(df_entry, symbol, entry_tf)
    else:
        print(f"📦 Dùng cache: {trend_tf}={len(df_trend)} | {entry_tf}={len(df_entry)}")

    df_entry = filter_weekdays(df_entry)
    df_trend = filter_weekdays(df_trend)
    print(f"📅 Sau lọc T7/CN: {trend_tf}={len(df_trend)} | {entry_tf}={len(df_entry)}")

    # Chạy backtest 1 lần với config hiện tại
    print("\n🔄 Chạy backtest baseline (config.json hiện tại)...")
    trades, _, _ = run_backtest(
        df_entry, df_trend,
        tp_factor=cfg.get("tp_factor", 1.0),
        sl_factor=cfg.get("sl_factor", 0.5),
        min_rr=cfg.get("min_rr_ratio", 1.5),
        ema_fast=cfg.get("ema_fast", 5),
        ema_mid=cfg.get("ema_mid", 10),
        ema_slow=cfg.get("ema_slow", 20),
        bb_period=cfg.get("bb_period", 20),
        bb_std=cfg.get("bb_std", 2.0),
        cooldown_bars=cfg.get("cooldown", 60),
        min_ema_spread=cfg.get("min_ema_spread", 0.15),
        min_adx=cfg.get("min_adx", 20),
        use_macd_filter=cfg.get("use_macd_filter", True),
        use_willr_filter=cfg.get("use_willr_filter", True),
        willr_low=cfg.get("willr_low", -85),
        willr_high=cfg.get("willr_high", -15),
        use_atr_filter=cfg.get("use_atr_filter", True),
        use_rsi5_filter=cfg.get("use_rsi5_filter", True),
        rsi5_long_min=cfg.get("rsi5_long_min", 55),
        rsi5_short_max=cfg.get("rsi5_short_max", 45),
        min_atr_pct=cfg.get("min_atr_pct", 0.03),
        min_confluence=cfg.get("min_confluence", 3),
        use_stoch_filter=cfg.get("use_stoch_filter", True),
        use_session_filter=cfg.get("use_session_filter", False),
        skip_hours=cfg.get("skip_hours", []),
        use_trend_exit=cfg.get("use_trend_exit", False),
        use_hmm_regime=cfg.get("use_hmm_regime", False),
        hmm_n_states=cfg.get("hmm_n_states", 3),
        hmm_lookback=cfg.get("hmm_lookback", 500),
        hmm_retrain_bars=cfg.get("hmm_retrain_bars", 100),
        hmm_allow_volatile=cfg.get("hmm_allow_volatile", False),
        use_ob_os_blocker=cfg.get("use_ob_os_blocker", False),
        ob_rsi14_threshold=cfg.get("ob_rsi14_threshold", 85),
        os_rsi14_threshold=cfg.get("os_rsi14_threshold", 15),
        ob_stoch_threshold=cfg.get("ob_stoch_threshold", 80),
        os_stoch_threshold=cfg.get("os_stoch_threshold", 20),
        min_bb_width=cfg.get("min_bb_width", 0),
        use_ema5_direction=cfg.get("use_ema5_direction", False),
    )

    # Thống kê phân phối rsi5 tại entry
    print("\n📊 PHÂN PHỐI RSI5 TẠI ENTRY (baseline):")
    longs  = [t.get("rsi5") for t in trades if t["side"] == "LONG"  and pd.notna(t.get("rsi5"))]
    shorts = [t.get("rsi5") for t in trades if t["side"] == "SHORT" and pd.notna(t.get("rsi5"))]
    if longs:
        s = pd.Series(longs)
        print(f"  LONG  (n={len(longs)}):  min={s.min():.1f}  p25={s.quantile(0.25):.1f}  median={s.median():.1f}  p75={s.quantile(0.75):.1f}  p90={s.quantile(0.90):.1f}  max={s.max():.1f}")
        print(f"    • rsi5 > 90: {(s > 90).sum()} lệnh  |  rsi5 > 85: {(s > 85).sum()} lệnh")
    if shorts:
        s = pd.Series(shorts)
        print(f"  SHORT (n={len(shorts)}): min={s.min():.1f}  p10={s.quantile(0.10):.1f}  p25={s.quantile(0.25):.1f}  median={s.median():.1f}  p75={s.quantile(0.75):.1f}  max={s.max():.1f}")
        print(f"    • rsi5 < 10: {(s < 10).sum()} lệnh  |  rsi5 < 15: {(s < 15).sum()} lệnh")

    # So sánh 3 kịch bản
    print("\n" + "═" * 64)
    print("  KẾT QUẢ 3 KỊCH BẢN")
    print("═" * 64)
    for label, long_cap, short_cap in SCENARIOS:
        filtered = apply_rsi5_cap(trades, long_cap, short_cap)
        summarize(label, filtered, baseline_trades=trades if long_cap or short_cap else None)

    # Chi tiết lệnh bị cắt cho từng kịch bản có cap
    for label, long_cap, short_cap in SCENARIOS[1:]:
        print(f"\n── Lệnh bị cắt bởi {label} ──")
        inspect_cut_trades(trades, long_cap, short_cap)

    print("\n" + "═" * 64)
    print("  ✅ HOÀN TẤT. Nếu cap cắt trade thua nhiều hơn trade thắng → đáng bật.")
    print("═" * 64)


if __name__ == "__main__":
    main()
