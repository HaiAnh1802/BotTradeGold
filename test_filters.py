"""
So sánh ảnh hưởng từng filter đến winrate.
Chạy 5 kịch bản: tắt hết → bật từng cái 1.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import load_cache, filter_weekdays, run_backtest, analyze_trades

# Load config
with open("config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

symbol = cfg.get("symbol", "XAUT_USDT")
trend_tf = cfg.get("trend_timeframe", "15m")
entry_tf = cfg.get("entry_timeframe", "1m")

# Load cached data
df_trend = load_cache(symbol, trend_tf)
df_entry = load_cache(symbol, entry_tf)

if df_trend.empty or df_entry.empty:
    print("Khong co cache data! Chay backtest.py truoc.")
    sys.exit(1)

df_entry = filter_weekdays(df_entry)
df_trend = filter_weekdays(df_trend)
print(f"Data: {len(df_entry)} nen {entry_tf}, {len(df_trend)} nen {trend_tf}\n")

# Base params (giống config)
base = dict(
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
    willr_low=cfg.get("willr_low", -85),
    willr_high=cfg.get("willr_high", -15),
    rsi5_long_min=cfg.get("rsi5_long_min", 55),
    rsi5_short_max=cfg.get("rsi5_short_max", 45),
    min_atr_pct=cfg.get("min_atr_pct", 0.03),
    min_confluence=cfg.get("min_confluence", 2),
    use_session_filter=cfg.get("use_session_filter", False),
    skip_hours=cfg.get("skip_hours", []),
    use_trend_exit=cfg.get("use_trend_exit", False),
    use_hmm_regime=False,
    use_macd_filter=False,
)

# 5 scenarios
scenarios = [
    ("ALL OFF (baseline)",    dict(use_rsi5_filter=False, use_willr_filter=False, use_atr_filter=False, use_stoch_filter=False)),
    ("RSI5 only",             dict(use_rsi5_filter=True,  use_willr_filter=False, use_atr_filter=False, use_stoch_filter=False)),
    ("WillR only",            dict(use_rsi5_filter=False, use_willr_filter=True,  use_atr_filter=False, use_stoch_filter=False)),
    ("ATR only",              dict(use_rsi5_filter=False, use_willr_filter=False, use_atr_filter=True,  use_stoch_filter=False)),
    ("Stoch only",            dict(use_rsi5_filter=False, use_willr_filter=False, use_atr_filter=False, use_stoch_filter=True)),
]

results = []

for name, overrides in scenarios:
    params = {**base, **overrides}
    print(f"\n{'='*60}")
    print(f"  >>> {name}")
    print(f"{'='*60}")
    trades, _, _ = run_backtest(df_entry.copy(), df_trend.copy(), **params)
    stats = analyze_trades(trades)
    results.append((name, stats, len(trades)))
    if stats:
        print(f"  Trades: {stats['total']} | WR: {stats['winrate']:.1f}% | "
              f"PnL: {stats['total_pnl']:+.3f}% | MaxDD: {stats['max_drawdown']:.3f}%")

# Summary
print(f"\n\n{'='*80}")
print(f"  TONG KET SO SANH FILTER")
print(f"{'='*80}")
print(f"  {'Scenario':<22} {'Trades':>6} {'WR%':>7} {'PnL%':>9} {'AvgW%':>8} {'AvgL%':>8} {'MaxDD%':>8} {'PF':>6}")
print(f"  {'─'*75}")

for name, stats, _ in results:
    if stats:
        gross_p = stats.get('total_pnl', 0)
        avg_w = stats.get('avg_win', 0)
        avg_l = stats.get('avg_loss', 0)
        pf = abs(avg_w / avg_l) if avg_l != 0 else 0
        print(f"  {name:<22} {stats['total']:>6} {stats['winrate']:>6.1f}% {stats['total_pnl']:>+8.3f}% "
              f"{avg_w:>+7.3f}% {avg_l:>+7.3f}% {stats['max_drawdown']:>7.3f}% {pf:>5.2f}")
    else:
        print(f"  {name:<22}      0     N/A       N/A")

print()
