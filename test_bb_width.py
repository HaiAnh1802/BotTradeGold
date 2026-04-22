"""Test: min BB width on 1m — avoid entries when BB too narrow (squeeze/ranging)."""
import json, sys
import pandas as pd
import numpy as np
from backtest import run_backtest, load_cache, filter_weekdays
from indicators import add_indicators

cfg = json.load(open('config.json', encoding='utf-8'))

df_1m = load_cache(cfg['symbol'], cfg['entry_timeframe'])
df_15m = load_cache(cfg['symbol'], cfg['trend_timeframe'])
if df_1m is None or df_15m is None:
    print("No cache data!"); sys.exit(1)

df_1m = filter_weekdays(df_1m)
df_15m = filter_weekdays(df_15m)

# Analyze 1m BB width distribution
df_1m_ind = add_indicators(df_1m.copy(), cfg.get('ema_fast',5), cfg.get('ema_mid',10),
                            cfg.get('ema_slow',20), cfg.get('bb_period',20), cfg.get('bb_std',2))
bw = df_1m_ind['bb_width'].dropna()
print(f"1m BB Width distribution ({len(bw)} candles):")
for p in [10, 20, 25, 30, 40, 50, 60, 75, 90]:
    print(f"  P{p}: {bw.quantile(p/100):.2f}")
print(f"  Mean: {bw.mean():.2f}, Std: {bw.std():.2f}")
print()

base_params = dict(
    tp_factor=cfg.get('tp_factor', 1.0),
    sl_factor=cfg.get('sl_factor', 0.5),
    min_rr=cfg.get('min_rr_ratio', 1.5),
    ema_fast=cfg.get('ema_fast', 5),
    ema_mid=cfg.get('ema_mid', 10),
    ema_slow=cfg.get('ema_slow', 20),
    bb_period=cfg.get('bb_period', 20),
    bb_std=cfg.get('bb_std', 2.0),
    cooldown_bars=cfg.get('cooldown', 60),
    min_ema_spread=cfg.get('min_ema_spread', 0.15),
    min_adx=cfg.get('min_adx', 20),
    use_macd_filter=cfg.get('use_macd_filter', False),
    use_willr_filter=cfg.get('use_willr_filter', False),
    use_atr_filter=cfg.get('use_atr_filter', True),
    use_rsi5_filter=cfg.get('use_rsi5_filter', True),
    rsi5_long_min=cfg.get('rsi5_long_min', 52),
    rsi5_short_max=cfg.get('rsi5_short_max', 48),
    min_atr_pct=cfg.get('min_atr_pct', 0.1),
    min_confluence=cfg.get('min_confluence', 2),
    use_stoch_filter=cfg.get('use_stoch_filter', True),
    use_session_filter=cfg.get('use_session_filter', False),
    skip_hours=cfg.get('skip_hours', []),
    use_trend_exit=cfg.get('use_trend_exit', True),
    use_hmm_regime=cfg.get('use_hmm_regime', True),
    hmm_n_states=cfg.get('hmm_n_states', 3),
    hmm_lookback=cfg.get('hmm_lookback', 500),
    hmm_retrain_bars=cfg.get('hmm_retrain_bars', 100),
    use_ob_os_blocker=cfg.get('use_ob_os_blocker', True),
    ob_rsi14_threshold=cfg.get('ob_rsi14_threshold', 85),
    os_rsi14_threshold=cfg.get('os_rsi14_threshold', 15),
    ob_stoch_threshold=cfg.get('ob_stoch_threshold', 80),
    os_stoch_threshold=cfg.get('os_stoch_threshold', 20),
)

def analyze(label, trades):
    if not trades:
        print(f"  {label}: No trades"); return
    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    total_pnl = sum(t['pnl_pct'] for t in trades)
    wr = len(wins)/len(trades)*100
    gp = sum(t['pnl_pct'] for t in wins) if wins else 0
    gl = abs(sum(t['pnl_pct'] for t in losses)) if losses else 0.001
    pf = gp/gl if gl > 0 else 999
    equity = peak = max_dd = 0
    for t in trades:
        equity += t['pnl_pct']
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    # Avg BB width at entry
    avg_bw = np.mean([t.get('bb_width', 0) for t in trades]) if trades else 0
    print(f"  {label}: T={len(trades)} W={len(wins)} WR={wr:.1f}% PnL={total_pnl:+.3f}% PF={pf:.2f} MaxDD={max_dd:.3f}% AvgBW={avg_bw:.2f}")

print(f"{'='*90}")
print(f"1m MIN BB WIDTH FILTER TEST")
print(f"{'='*90}")

# Baseline
trades_base, _, _ = run_backtest(df_1m.copy(), df_15m.copy(), **base_params)
analyze("Baseline (no min_bb_width)", trades_base)

# Analyze losing trades BB width vs winning trades
wins_bw = [t.get('bb_width', 0) for t in trades_base if t['pnl_pct'] > 0]
loss_bw = [t.get('bb_width', 0) for t in trades_base if t['pnl_pct'] <= 0]
print(f"\n  BB Width by result:")
print(f"    Winners avg: {np.mean(wins_bw):.2f}, median: {np.median(wins_bw):.2f}")
print(f"    Losers avg:  {np.mean(loss_bw):.2f}, median: {np.median(loss_bw):.2f}")
print(f"    Winners P25: {np.percentile(wins_bw, 25):.2f}")
print(f"    Losers P25:  {np.percentile(loss_bw, 25):.2f}")

# Test different min_bb_width thresholds
print()
for min_bw in [2, 3, 4, 5, 6, 7, 8, 10, 12]:
    filtered = [t for t in trades_base if t.get('bb_width', 0) >= min_bw]
    blocked = [t for t in trades_base if t.get('bb_width', 0) < min_bw]
    b_wins = len([t for t in blocked if t['pnl_pct'] > 0])
    b_losses = len([t for t in blocked if t['pnl_pct'] <= 0])
    b_pnl = sum(t['pnl_pct'] for t in blocked)
    print(f"  min_bw={min_bw:2d}: blocked {len(blocked)} (W={b_wins} L={b_losses} PnL={b_pnl:+.3f}%)", end="")
    if filtered:
        wins = [t for t in filtered if t['pnl_pct'] > 0]
        losses = [t for t in filtered if t['pnl_pct'] <= 0]
        total_pnl = sum(t['pnl_pct'] for t in filtered)
        wr = len(wins)/len(filtered)*100
        gp = sum(t['pnl_pct'] for t in wins) if wins else 0
        gl = abs(sum(t['pnl_pct'] for t in losses)) if losses else 0.001
        pf = gp/gl if gl > 0 else 999
        print(f" → T={len(filtered)} WR={wr:.1f}% PnL={total_pnl:+.3f}% PF={pf:.2f}")
    else:
        print(" → No trades left")
