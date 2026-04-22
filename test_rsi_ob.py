"""
Backtest RSI5 overbought/oversold blocker scenarios.
"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

from backtest import run_backtest, load_cache, filter_weekdays

with open('config.json', encoding='utf-8') as f:
    base = json.load(f)

# Load cached data
symbol = base.get('symbol', 'XAUT_USDT')
trend_tf = base.get('trend_timeframe', '15m')
entry_tf = base.get('entry_timeframe', '1m')

df_entry = filter_weekdays(load_cache(symbol, entry_tf))
df_trend = filter_weekdays(load_cache(symbol, trend_tf))
print(f"Data: {len(df_entry)} entry candles, {len(df_trend)} trend candles")

# Scenarios: (name, rsi5_ob, rsi5_os) 
scenarios = [
    ("Baseline (no block)",   None,  None),
    ("OB>85 / OS<15",         85,    15),
    ("OB>80 / OS<20",         80,    20),
    ("OB>75 / OS<25",         75,    25),
    ("OB>70 / OS<30",         70,    30),
]

print("="*80)
print("RSI5 OVERBOUGHT/OVERSOLD BLOCKER TEST")
print("="*80)

results = []

for name, ob, os_val in scenarios:
    cfg = base.copy()
    cfg['rsi5_ob_threshold'] = ob
    cfg['rsi5_os_threshold'] = os_val
    
    try:
        trades, _, _ = run_backtest(
            df_entry.copy(), df_trend.copy(),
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
            use_macd_filter=cfg.get("use_macd_filter", False),
            use_willr_filter=cfg.get("use_willr_filter", False),
            use_atr_filter=cfg.get("use_atr_filter", True),
            use_rsi5_filter=cfg.get("use_rsi5_filter", True),
            rsi5_long_min=cfg.get("rsi5_long_min", 52),
            rsi5_short_max=cfg.get("rsi5_short_max", 48),
            rsi5_ob_threshold=ob,
            rsi5_os_threshold=os_val,
            min_atr_pct=cfg.get("min_atr_pct", 0.1),
            min_confluence=cfg.get("min_confluence", 2),
            use_stoch_filter=cfg.get("use_stoch_filter", True),
        )
        total = len(trades)
        wins = sum(1 for t in trades if t.get('pnl_pct', 0) > 0)
        wr = wins/total*100 if total > 0 else 0
        pnl = sum(t.get('pnl_pct', 0) for t in trades)
        gross_w = sum(t['pnl_pct'] for t in trades if t['pnl_pct'] > 0)
        gross_l = abs(sum(t['pnl_pct'] for t in trades if t['pnl_pct'] <= 0))
        pf = gross_w / gross_l if gross_l > 0 else float('inf')
        # Max drawdown
        cum = 0; dd = 0; peak = 0
        for t in trades:
            cum += t.get('pnl_pct', 0)
            peak = max(peak, cum)
            dd = max(dd, peak - cum)
        results.append((name, total, wins, wr, pnl, pf, dd))
        print(f"\n  {name}: Trades={total} WR={wr:.1f}% PnL={pnl:+.3f}% PF={pf:.2f}")
    except Exception as e:
        import traceback
        print(f"\n  {name}: ERROR - {e}")
        traceback.print_exc()

print(f"\n{'='*80}")
print(f"{'Scenario':<25} {'Trades':>6} {'WR%':>6} {'PnL%':>10} {'PF':>6} {'MaxDD%':>8}")
print(f"{'─'*25} {'─'*6} {'─'*6} {'─'*10} {'─'*6} {'─'*8}")
for name, total, wins, wr, pnl, pf, dd in results:
    print(f"{name:<25} {total:>6} {wr:>5.1f}% {pnl:>+9.3f}% {pf:>6.2f} {dd:>7.3f}%")
print(f"{'='*80}")
