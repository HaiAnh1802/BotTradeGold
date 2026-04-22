"""
Test HMM soft-gating variants:
  A: No HMM (baseline)
  B: HMM hard-block RANGING (current)
  C: RANGING +2 confluence, VOLATILE +1 (soft)
  D: RANGING +1 confluence, VOLATILE +1 (softer)
  E: RANGING +1 confluence, VOLATILE +0 (softest)
"""
import sys, os, json, warnings
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")

from backtest import load_cache, filter_weekdays, run_backtest, analyze_trades

with open("config.json", encoding="utf-8") as f:
    cfg = json.load(f)

df_1m = filter_weekdays(load_cache(cfg["symbol"], cfg["entry_timeframe"]))
df_15m = filter_weekdays(load_cache(cfg["symbol"], cfg["trend_timeframe"]))

common = dict(
    tp_factor=cfg.get("tp_factor", 1),
    sl_factor=cfg.get("sl_factor", 0.5),
    min_rr=cfg.get("min_rr_ratio", 1.5),
    ema_fast=cfg.get("ema_fast", 5),
    ema_mid=cfg.get("ema_mid", 10),
    ema_slow=cfg.get("ema_slow", 20),
    bb_period=cfg.get("bb_period", 20),
    bb_std=cfg.get("bb_std", 2),
    min_ema_spread=cfg.get("min_ema_spread", 0.15),
    min_ema_spread_entry=cfg.get("min_ema_spread_entry", 0),
    min_adx=cfg.get("min_adx", 20),
    use_macd_filter=cfg.get("use_macd_filter", False),
    use_willr_filter=cfg.get("use_willr_filter", True),
    willr_low=cfg.get("willr_low", -85),
    willr_high=cfg.get("willr_high", -15),
    use_atr_filter=cfg.get("use_atr_filter", True),
    use_rsi5_filter=cfg.get("use_rsi5_filter", True),
    rsi5_long_min=cfg.get("rsi5_long_min", 57),
    rsi5_short_max=cfg.get("rsi5_short_max", 45),
    min_atr_pct=cfg.get("min_atr_pct", 0.1),
    require_entry_ema_align=cfg.get("require_entry_ema_align", False),
    min_confluence=cfg.get("min_confluence", 4),
    use_stoch_filter=cfg.get("use_stoch_filter", True),
    require_ema_1m_strict=cfg.get("require_ema_1m_strict", False),
    use_session_filter=cfg.get("use_session_filter", True),
    skip_hours=cfg.get("skip_hours", [3, 4, 7]),
    use_trend_exit=cfg.get("use_trend_exit", True),
)

hmm_base = dict(
    hmm_n_states=cfg.get("hmm_n_states", 3),
    hmm_lookback=cfg.get("hmm_lookback", 500),
    hmm_retrain_bars=cfg.get("hmm_retrain_bars", 100),
)

# We need to patch backtest's HMM logic for each variant
# Instead of modifying the code, we'll use different min_confluence values
# by running with use_hmm_regime=False and manually adjusting

# Actually, let's just temporarily patch the backtest function for each run
# by importing and monkey-patching

import backtest as bt
import numpy as np
from datetime import datetime
from indicators import add_indicators
from strategy import detect_trend, detect_entry
from regime_detector import RegimeDetector


def run_variant(label, ranging_boost, volatile_boost, hard_block_ranging=False):
    """Run backtest with custom HMM gating."""
    df_1m_c = df_1m.copy()
    df_15m_c = df_15m.copy()
    
    ema_fast = common['ema_fast']
    ema_mid = common['ema_mid'] 
    ema_slow = common['ema_slow']
    bb_period = common['bb_period']
    bb_std = common['bb_std']
    min_confluence = common['min_confluence']
    
    df_15m_ind = add_indicators(df_15m_c, ema_fast, ema_mid, ema_slow, bb_period, bb_std)
    df_1m_ind = add_indicators(df_1m_c, ema_fast, ema_mid, ema_slow, bb_period, bb_std)
    
    # HMM regime detection
    detector = RegimeDetector(n_states=hmm_base['hmm_n_states'],
                               lookback=hmm_base['hmm_lookback'],
                               retrain_interval=hmm_base['hmm_retrain_bars'])
    regime_series = detector.get_regime_series(df_15m_ind)
    regime_cache = {}
    for idx in range(len(df_15m_ind)):
        regime_cache[df_15m_ind.iloc[idx]['time']] = regime_series.iloc[idx]
    
    # Trend cache
    trend_cache = {}
    for i in range(21, len(df_15m_ind)):
        window = df_15m_ind.iloc[:i + 1]
        trend = detect_trend(window, common['min_ema_spread'], min_adx=common['min_adx'])
        trend_cache[df_15m_ind.iloc[i]['time']] = trend
    
    times_15m = sorted(trend_cache.keys())
    
    def get_trend_at(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        return trend_cache[times_15m[idx]] if idx >= 0 else "NEUTRAL"
    
    def get_regime_at(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        return regime_cache.get(times_15m[idx], "UNKNOWN") if idx >= 0 else "UNKNOWN"
    
    trades = []
    in_position = False
    cooldown_until = 0
    position = None
    half_closed = False
    cooldown_bars = 60
    lookback = max(30, bb_period + 5)
    
    skip_hours = common.get('skip_hours', [])
    
    for i in range(lookback, len(df_1m_ind)):
        bar = df_1m_ind.iloc[i]
        ts = bar['time']
        
        # TP/SL check (simplified - same as backtest.py)
        if in_position and position:
            high = bar['high']
            low = bar['low']
            entry = position['entry']
            
            if position['side'] == 'LONG':
                half_tp = entry + (position['tp'] - entry) * 0.5
                if low <= position['sl']:
                    if half_closed:
                        pnl_pct = position.get('pnl_half', 0)
                        position['result'] = 'HALF_TP'
                    else:
                        pnl_pct = ((position['sl'] - entry) / entry) * 100
                        position['result'] = 'SL'
                    position['exit'] = position['sl']
                    position['exit_time'] = ts
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None
                    continue
                if not half_closed and high >= half_tp:
                    position['pnl_half'] = ((half_tp - entry) / entry) * 100 * 0.5
                    position['sl'] = entry
                    half_closed = True
                if high >= position['tp']:
                    if half_closed:
                        pnl_pct = position['pnl_half'] + ((position['tp'] - entry) / entry) * 100 * 0.5
                    else:
                        pnl_pct = ((position['tp'] - entry) / entry) * 100
                    position['exit'] = position['tp']
                    position['exit_time'] = ts
                    position['result'] = 'TP'
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None
                    continue
            else:  # SHORT
                half_tp = entry - (entry - position['tp']) * 0.5
                if high >= position['sl']:
                    if half_closed:
                        pnl_pct = position.get('pnl_half', 0)
                        position['result'] = 'HALF_TP'
                    else:
                        pnl_pct = ((entry - position['sl']) / entry) * 100
                        position['result'] = 'SL'
                    position['exit'] = position['sl']
                    position['exit_time'] = ts
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None
                    continue
                if not half_closed and low <= half_tp:
                    position['pnl_half'] = ((entry - half_tp) / entry) * 100 * 0.5
                    position['sl'] = entry
                    half_closed = True
                if low <= position['tp']:
                    if half_closed:
                        pnl_pct = position['pnl_half'] + ((entry - position['tp']) / entry) * 100 * 0.5
                    else:
                        pnl_pct = ((entry - position['tp']) / entry) * 100
                    position['exit'] = position['tp']
                    position['exit_time'] = ts
                    position['result'] = 'TP'
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None
                    continue
        
        # Trend exit
        if in_position and position and common.get('use_trend_exit'):
            current_trend = get_trend_at(ts)
            expected = "BULLISH" if position['side'] == 'LONG' else "BEARISH"
            if current_trend != expected:
                entry = position['entry']
                exit_price = bar['close']
                if half_closed:
                    if position['side'] == 'LONG':
                        pnl_remain = ((exit_price - entry) / entry) * 100 * 0.5
                    else:
                        pnl_remain = ((entry - exit_price) / entry) * 100 * 0.5
                    pnl_pct = position.get('pnl_half', 0) + pnl_remain
                else:
                    if position['side'] == 'LONG':
                        pnl_pct = ((exit_price - entry) / entry) * 100
                    else:
                        pnl_pct = ((entry - exit_price) / entry) * 100
                position['exit'] = exit_price
                position['exit_time'] = ts
                position['result'] = 'TREND_EXIT'
                position['pnl_pct'] = pnl_pct
                position['duration'] = (ts - position['entry_time']) / 60
                trades.append(position)
                in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None
                continue
        
        if in_position or i < cooldown_until:
            continue
        
        trend = get_trend_at(ts)
        
        # HMM gate
        effective_confluence = min_confluence
        regime = get_regime_at(ts)
        if regime == "RANGING":
            if hard_block_ranging:
                continue
            effective_confluence = min_confluence + ranging_boost
        elif regime == "VOLATILE":
            effective_confluence = min_confluence + volatile_boost
        
        # Session filter
        if skip_hours:
            bar_hour = datetime.fromtimestamp(ts).hour
            if bar_hour in skip_hours:
                continue
        
        window = df_1m_ind.iloc[max(0, i - lookback):i + 1].copy().reset_index(drop=True)
        signal = detect_entry(window, trend,
                              common['tp_factor'], common['sl_factor'], common['min_rr'],
                              min_ema_spread_entry=common['min_ema_spread_entry'],
                              use_macd_filter=common['use_macd_filter'],
                              use_willr_filter=common['use_willr_filter'],
                              willr_low=common['willr_low'],
                              willr_high=common['willr_high'],
                              use_atr_filter=common['use_atr_filter'],
                              use_rsi5_filter=common['use_rsi5_filter'],
                              rsi5_long_min=common['rsi5_long_min'],
                              rsi5_short_max=common['rsi5_short_max'],
                              min_atr_pct=common['min_atr_pct'],
                              require_entry_ema_align=common['require_entry_ema_align'],
                              min_confluence=effective_confluence,
                              use_stoch_filter=common['use_stoch_filter'],
                              require_ema_1m_strict=common['require_ema_1m_strict'])
        
        if signal:
            position = {
                'side': signal.side,
                'entry': signal.entry_price,
                'tp': signal.take_profit,
                'sl': signal.stop_loss,
                'entry_time': ts,
                'trend': trend,
                'regime': regime,
                'reason': signal.reason,
                'score': signal.score,
                'pnl_pct': 0,
            }
            in_position = True
    
    # Close open
    if in_position and position:
        last = df_1m_ind.iloc[-1]
        if half_closed:
            if position['side'] == 'LONG':
                pnl_remain = ((last['close'] - position['entry']) / position['entry']) * 100 * 0.5
            else:
                pnl_remain = ((position['entry'] - last['close']) / position['entry']) * 100 * 0.5
            pnl_pct = position.get('pnl_half', 0) + pnl_remain
        else:
            if position['side'] == 'LONG':
                pnl_pct = ((last['close'] - position['entry']) / position['entry']) * 100
            else:
                pnl_pct = ((position['entry'] - last['close']) / position['entry']) * 100
        position['exit'] = last['close']
        position['exit_time'] = last['time']
        position['result'] = 'OPEN'
        position['pnl_pct'] = pnl_pct
        position['duration'] = (last['time'] - position['entry_time']) / 60
        trades.append(position)
    
    return trades


print("=" * 70)
print("  HMM SOFT-GATING COMPARISON")
print("=" * 70)

variants = []

# A: No HMM
print("\n  [A] No HMM (baseline)...")
trades_a, _, _ = run_backtest(df_1m.copy(), df_15m.copy(), use_hmm_regime=False, **common)
variants.append(("A: No HMM", trades_a))

# B: Hard-block RANGING, VOLATILE +1 (old default)
print("  [B] Hard-block RANGING, VOLATILE +1...")
trades_b = run_variant("B", ranging_boost=0, volatile_boost=1, hard_block_ranging=True)
variants.append(("B: Hard RANGING", trades_b))

# C: RANGING +2, VOLATILE +1
print("  [C] RANGING +2, VOLATILE +1...")
trades_c = run_variant("C", ranging_boost=2, volatile_boost=1)
variants.append(("C: R+2 V+1", trades_c))

# D: RANGING +1, VOLATILE +1
print("  [D] RANGING +1, VOLATILE +1...")
trades_d = run_variant("D", ranging_boost=1, volatile_boost=1)
variants.append(("D: R+1 V+1", trades_d))

# E: RANGING +1, VOLATILE +0
print("  [E] RANGING +1, VOLATILE +0...")
trades_e = run_variant("E", ranging_boost=1, volatile_boost=0)
variants.append(("E: R+1 V+0", trades_e))

# F: RANGING +0, VOLATILE +1 (only volatile gated)
print("  [F] RANGING +0, VOLATILE +1...")
trades_f = run_variant("F", ranging_boost=0, volatile_boost=1)
variants.append(("F: R+0 V+1", trades_f))

# Print results
print("\n" + "=" * 70)
print(f"  {'Variant':<20s}  {'Trades':>6s}  {'WR':>6s}  {'PnL':>8s}  {'PF':>6s}  {'DD':>6s}  {'AvgPnL':>7s}  {'MaxLoss':>8s}")
print("=" * 70)

for label, trades in variants:
    if not trades:
        print(f"  {label:<20s}  {'0':>6s}")
        continue
    
    import pandas as pd
    df_t = pd.DataFrame(trades)
    total = len(df_t)
    completed = df_t[df_t['result'].isin(['TP', 'SL', 'HALF_TP', 'TREND_EXIT'])]
    wins = len(df_t[(df_t['result'].isin(['TP', 'HALF_TP'])) | ((df_t['result'] == 'TREND_EXIT') & (df_t['pnl_pct'] >= 0))])
    losses = len(completed) - wins
    wr = wins / len(completed) * 100 if len(completed) > 0 else 0
    pnl = df_t['pnl_pct'].sum()
    avg_pnl = df_t['pnl_pct'].mean()
    
    gross_profit = df_t[df_t['pnl_pct'] > 0]['pnl_pct'].sum()
    gross_loss = abs(df_t[df_t['pnl_pct'] < 0]['pnl_pct'].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else 999
    
    max_dd = 0
    peak = 0
    cum = 0
    for _, t in df_t.iterrows():
        cum += t['pnl_pct']
        if cum > peak: peak = cum
        dd = peak - cum
        if dd > max_dd: max_dd = dd
    
    worst = df_t['pnl_pct'].min()
    
    print(f"  {label:<20s}  {total:>6d}  {wr:>5.1f}%  {pnl:>+7.2f}%  {pf:>5.2f}  {max_dd:>5.2f}%  {avg_pnl:>+6.3f}%  {worst:>+7.3f}%")

# Regime breakdown for best variant
print("\n" + "-" * 70)
print("  REGIME BREAKDOWN per variant:")
print("-" * 70)

for label, trades in variants:
    if not trades:
        continue
    regime_stats = {}
    for t in trades:
        r = t.get('regime', 'N/A')
        if r not in regime_stats:
            regime_stats[r] = {'total': 0, 'wins': 0, 'pnl': 0}
        regime_stats[r]['total'] += 1
        if t.get('pnl_pct', 0) >= 0:
            regime_stats[r]['wins'] += 1
        regime_stats[r]['pnl'] += t.get('pnl_pct', 0)
    
    parts = []
    for r in ['TRENDING', 'VOLATILE', 'RANGING', 'N/A']:
        if r in regime_stats:
            s = regime_stats[r]
            wr = s['wins'] / s['total'] * 100 if s['total'] > 0 else 0
            parts.append(f"{r}:{s['total']}t/{wr:.0f}%WR/{s['pnl']:+.1f}%")
    
    print(f"  {label:<20s}  {' | '.join(parts)}")

print()
