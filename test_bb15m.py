"""Test: BB 15m expanding filter — chỉ trade khi BB 15m mở rộng."""
import json, sys
import pandas as pd
import numpy as np
from backtest import run_backtest, load_cache
from indicators import add_indicators

cfg = json.load(open('config.json', encoding='utf-8'))

# Load data
df_1m = load_cache(cfg['symbol'], cfg['entry_timeframe'])
df_15m = load_cache(cfg['symbol'], cfg['trend_timeframe'])

if df_1m is None or df_15m is None:
    print("No cache data!")
    sys.exit(1)

# Filter weekdays
from backtest import filter_weekdays
df_1m = filter_weekdays(df_1m)
df_15m = filter_weekdays(df_15m)
print(f"Data: {len(df_1m)} entry, {len(df_15m)} trend candles\n")

# Add indicators to 15m to check BB stats
df_15m_ind = add_indicators(df_15m, cfg.get('ema_fast',5), cfg.get('ema_mid',10), 
                             cfg.get('ema_slow',20), cfg.get('bb_period',20), cfg.get('bb_std',2))

# Analyze 15m BB width patterns
bw = df_15m_ind['bb_width'].dropna()
bw_expanding = sum(1 for i in range(2, len(df_15m_ind)) 
                   if df_15m_ind.iloc[i]['bb_width'] > df_15m_ind.iloc[i-1]['bb_width'])
bw_contracting = sum(1 for i in range(2, len(df_15m_ind)) 
                     if df_15m_ind.iloc[i]['bb_width'] < df_15m_ind.iloc[i-1]['bb_width'])
bw_flat = len(df_15m_ind) - 2 - bw_expanding - bw_contracting

print(f"15m BB Width stats:")
print(f"  Mean: {bw.mean():.2f}, Median: {bw.median():.2f}")
print(f"  P25: {bw.quantile(0.25):.2f}, P75: {bw.quantile(0.75):.2f}")
print(f"  Expanding: {bw_expanding}/{len(df_15m_ind)-2} ({bw_expanding/(len(df_15m_ind)-2)*100:.1f}%)")
print(f"  Contracting: {bw_contracting}/{len(df_15m_ind)-2} ({bw_contracting/(len(df_15m_ind)-2)*100:.1f}%)")
print(f"  Flat: {bw_flat}/{len(df_15m_ind)-2} ({bw_flat/(len(df_15m_ind)-2)*100:.1f}%)")

# === Run scenarios ===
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

def run_and_report(label, trades):
    if not trades:
        print(f"  {label}: No trades")
        return
    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    total_pnl = sum(t['pnl_pct'] for t in trades)
    wr = len(wins)/len(trades)*100 if trades else 0
    gross_profit = sum(t['pnl_pct'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl_pct'] for t in losses)) if losses else 0.001
    pf = gross_profit / gross_loss if gross_loss > 0 else 999
    
    # Max DD
    equity = 0
    peak = 0
    max_dd = 0
    for t in trades:
        equity += t['pnl_pct']
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd
    
    print(f"  {label}: T={len(trades)} W={len(wins)} WR={wr:.1f}% PnL={total_pnl:+.3f}% PF={pf:.2f} MaxDD={max_dd:.3f}%")

# Scenario 1: Baseline (current config)
print(f"\n{'='*80}")
print(f"15m BB EXPANDING FILTER TEST")
print(f"{'='*80}")

trades_base, _, _ = run_backtest(df_1m.copy(), df_15m.copy(), **base_params)
run_and_report("Baseline (no BB15m filter)", trades_base)

# Now test with BB 15m filter - we need to modify the backtest to add this
# Instead of modifying backtest.py, we'll post-process: 
# check what the 15m BB state was at each trade entry time

df_15m_ind2 = add_indicators(df_15m.copy(), cfg.get('ema_fast',5), cfg.get('ema_mid',10), 
                              cfg.get('ema_slow',20), cfg.get('bb_period',20), cfg.get('bb_std',2))
times_15m = df_15m_ind2['time'].values

def get_15m_bb_expanding(ts):
    idx = np.searchsorted(times_15m, ts, side='right') - 1
    if idx < 2:
        return None
    bw_now = df_15m_ind2.iloc[idx]['bb_width']
    bw_prev = df_15m_ind2.iloc[idx-1]['bb_width']
    bw_prev2 = df_15m_ind2.iloc[idx-2]['bb_width']
    if pd.isna(bw_now) or pd.isna(bw_prev) or pd.isna(bw_prev2):
        return None
    return bw_now > bw_prev  # BB expanding = width tăng so với nến trước

def get_15m_bb_expanding_strict(ts):
    """BB expanding 2 nến liên tiếp"""
    idx = np.searchsorted(times_15m, ts, side='right') - 1
    if idx < 2:
        return None
    bw_now = df_15m_ind2.iloc[idx]['bb_width']
    bw_prev = df_15m_ind2.iloc[idx-1]['bb_width']
    bw_prev2 = df_15m_ind2.iloc[idx-2]['bb_width']
    if pd.isna(bw_now) or pd.isna(bw_prev) or pd.isna(bw_prev2):
        return None
    return bw_now > bw_prev and bw_prev > bw_prev2

def get_15m_bb_not_contracting(ts):
    """BB not contracting (expanding OR flat)"""
    idx = np.searchsorted(times_15m, ts, side='right') - 1
    if idx < 1:
        return None
    bw_now = df_15m_ind2.iloc[idx]['bb_width']
    bw_prev = df_15m_ind2.iloc[idx-1]['bb_width']
    if pd.isna(bw_now) or pd.isna(bw_prev):
        return None
    return bw_now >= bw_prev  # Không thu hẹp

# Analyze: which trades would be filtered
scenarios = {
    "BB15m expanding (1 bar)": get_15m_bb_expanding,
    "BB15m expanding (2 bars strict)": get_15m_bb_expanding_strict,
    "BB15m not contracting": get_15m_bb_not_contracting,
}

for label, check_fn in scenarios.items():
    kept = []
    blocked = []
    for t in trades_base:
        bb_ok = check_fn(t['entry_time'])
        if bb_ok is None or bb_ok:
            kept.append(t)
        else:
            blocked.append(t)
    
    # Analyze blocked trades
    blocked_wins = len([t for t in blocked if t['pnl_pct'] > 0])
    blocked_losses = len([t for t in blocked if t['pnl_pct'] <= 0])
    blocked_pnl = sum(t['pnl_pct'] for t in blocked)
    
    print(f"\n  --- {label} ---")
    print(f"  Blocked: {len(blocked)} trades (W={blocked_wins} L={blocked_losses} PnL={blocked_pnl:+.3f}%)")
    run_and_report(f"After filter", kept)
