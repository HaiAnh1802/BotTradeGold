"""Test: EMA5 15m direction filter — chỉ LONG khi EMA5 15m đang tăng, SHORT khi đang giảm."""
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

# Analyze EMA5 direction on 15m
df_15m_ind = add_indicators(df_15m.copy(), cfg.get('ema_fast',5), cfg.get('ema_mid',10),
                             cfg.get('ema_slow',20), cfg.get('bb_period',20), cfg.get('bb_std',2))

ema5 = df_15m_ind['ema_fast'].dropna()
rising = sum(1 for i in range(1, len(df_15m_ind)) 
             if pd.notna(df_15m_ind.iloc[i]['ema_fast']) and pd.notna(df_15m_ind.iloc[i-1]['ema_fast'])
             and df_15m_ind.iloc[i]['ema_fast'] > df_15m_ind.iloc[i-1]['ema_fast'])
falling = sum(1 for i in range(1, len(df_15m_ind))
              if pd.notna(df_15m_ind.iloc[i]['ema_fast']) and pd.notna(df_15m_ind.iloc[i-1]['ema_fast'])
              and df_15m_ind.iloc[i]['ema_fast'] < df_15m_ind.iloc[i-1]['ema_fast'])
flat = len(df_15m_ind) - 1 - rising - falling
total = len(df_15m_ind) - 1
print(f"15m EMA5 direction ({total} bars):")
print(f"  Rising:  {rising} ({rising/total*100:.1f}%)")
print(f"  Falling: {falling} ({falling/total*100:.1f}%)")
print(f"  Flat:    {flat} ({flat/total*100:.1f}%)")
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
    min_bb_width=cfg.get('min_bb_width', 6),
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
    print(f"  {label}: T={len(trades)} W={len(wins)} WR={wr:.1f}% PnL={total_pnl:+.3f}% PF={pf:.2f} MaxDD={max_dd:.3f}%")

# Baseline
print(f"{'='*90}")
print(f"15m EMA5 DIRECTION FILTER TEST")
print(f"{'='*90}")

trades_base, _, _ = run_backtest(df_1m.copy(), df_15m.copy(), **base_params)
analyze("Baseline", trades_base)

# Build 15m EMA5 direction lookup
times_15m = df_15m_ind['time'].values

def get_ema5_direction(ts):
    """Get EMA5 direction at timestamp: 'rising', 'falling', 'flat'"""
    idx = np.searchsorted(times_15m, ts, side='right') - 1
    if idx < 1:
        return None
    ema_now = df_15m_ind.iloc[idx]['ema_fast']
    ema_prev = df_15m_ind.iloc[idx-1]['ema_fast']
    if pd.isna(ema_now) or pd.isna(ema_prev):
        return None
    diff = ema_now - ema_prev
    if diff > 0:
        return 'rising'
    elif diff < 0:
        return 'falling'
    return 'flat'

def get_ema5_direction_2bars(ts):
    """EMA5 rising/falling 2 bars liên tiếp (strict)"""
    idx = np.searchsorted(times_15m, ts, side='right') - 1
    if idx < 2:
        return None
    ema_now = df_15m_ind.iloc[idx]['ema_fast']
    ema_prev = df_15m_ind.iloc[idx-1]['ema_fast']
    ema_prev2 = df_15m_ind.iloc[idx-2]['ema_fast']
    if pd.isna(ema_now) or pd.isna(ema_prev) or pd.isna(ema_prev2):
        return None
    if ema_now > ema_prev and ema_prev > ema_prev2:
        return 'rising'
    elif ema_now < ema_prev and ema_prev < ema_prev2:
        return 'falling'
    return 'flat'

# Scenario 1: EMA5 direction must match (1 bar)
print("\n  --- EMA5 15m direction (1 bar) ---")
kept = []
blocked = []
for t in trades_base:
    d = get_ema5_direction(t['entry_time'])
    if d is None:
        kept.append(t); continue
    if t['side'] == 'LONG' and d == 'rising':
        kept.append(t)
    elif t['side'] == 'SHORT' and d == 'falling':
        kept.append(t)
    else:
        blocked.append(t)

b_w = len([t for t in blocked if t['pnl_pct'] > 0])
b_l = len([t for t in blocked if t['pnl_pct'] <= 0])
b_pnl = sum(t['pnl_pct'] for t in blocked)
print(f"  Blocked: {len(blocked)} (W={b_w} L={b_l} PnL={b_pnl:+.3f}%)")
analyze("After filter (1 bar)", kept)

# Analyze blocked by side
blocked_long = [t for t in blocked if t['side'] == 'LONG']
blocked_short = [t for t in blocked if t['side'] == 'SHORT']
bl_w = len([t for t in blocked_long if t['pnl_pct'] > 0])
bl_l = len([t for t in blocked_long if t['pnl_pct'] <= 0])
bs_w = len([t for t in blocked_short if t['pnl_pct'] > 0])
bs_l = len([t for t in blocked_short if t['pnl_pct'] <= 0])
print(f"    Blocked LONG:  {len(blocked_long)} (W={bl_w} L={bl_l})")
print(f"    Blocked SHORT: {len(blocked_short)} (W={bs_w} L={bs_l})")

# Scenario 2: EMA5 direction must match (2 bars strict)
print("\n  --- EMA5 15m direction (2 bars strict) ---")
kept2 = []
blocked2 = []
for t in trades_base:
    d = get_ema5_direction_2bars(t['entry_time'])
    if d is None:
        kept2.append(t); continue
    if t['side'] == 'LONG' and d == 'rising':
        kept2.append(t)
    elif t['side'] == 'SHORT' and d == 'falling':
        kept2.append(t)
    else:
        blocked2.append(t)

b_w2 = len([t for t in blocked2 if t['pnl_pct'] > 0])
b_l2 = len([t for t in blocked2 if t['pnl_pct'] <= 0])
b_pnl2 = sum(t['pnl_pct'] for t in blocked2)
print(f"  Blocked: {len(blocked2)} (W={b_w2} L={b_l2} PnL={b_pnl2:+.3f}%)")
analyze("After filter (2 bars)", kept2)

# Scenario 3: Block only flat/opposite (allow flat through)
print("\n  --- EMA5 15m: block opposite only (flat OK) ---")
kept3 = []
blocked3 = []
for t in trades_base:
    d = get_ema5_direction(t['entry_time'])
    if d is None:
        kept3.append(t); continue
    if t['side'] == 'LONG' and d == 'falling':
        blocked3.append(t)
    elif t['side'] == 'SHORT' and d == 'rising':
        blocked3.append(t)
    else:
        kept3.append(t)

b_w3 = len([t for t in blocked3 if t['pnl_pct'] > 0])
b_l3 = len([t for t in blocked3 if t['pnl_pct'] <= 0])
b_pnl3 = sum(t['pnl_pct'] for t in blocked3)
print(f"  Blocked: {len(blocked3)} (W={b_w3} L={b_l3} PnL={b_pnl3:+.3f}%)")
analyze("After filter (no opposite)", kept3)
