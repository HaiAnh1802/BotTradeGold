"""
Test OB/OS blocker on 15m (trend TF) instead of 1m.
Multiple approaches:
  1. RSI14 on 15m
  2. RSI5 on 15m
  3. Stochastic on 15m
"""
import json, sys, numpy as np
sys.stdout.reconfigure(encoding='utf-8')

from backtest import run_backtest, load_cache, filter_weekdays
from indicators import add_indicators

with open('config.json', encoding='utf-8') as f:
    base = json.load(f)

symbol = base.get('symbol', 'XAUT_USDT')
trend_tf = base.get('trend_timeframe', '15m')
entry_tf = base.get('entry_timeframe', '1m')

df_entry = filter_weekdays(load_cache(symbol, entry_tf))
df_trend = filter_weekdays(load_cache(symbol, trend_tf))
print(f"Data: {len(df_entry)} entry, {len(df_trend)} trend candles")

# Add indicators to 15m to see RSI distribution
df_15m_ind = add_indicators(df_trend.copy(),
    ema_fast=base.get('ema_fast',5),
    ema_mid=base.get('ema_mid',10),
    ema_slow=base.get('ema_slow',20))

# Print RSI stats on 15m
rsi14 = df_15m_ind['rsi'].dropna()
rsi5 = df_15m_ind['rsi5'].dropna()
stoch = df_15m_ind['stoch_k'].dropna()
print(f"\n15m RSI14: mean={rsi14.mean():.1f}, min={rsi14.min():.1f}, max={rsi14.max():.1f}")
print(f"15m RSI5:  mean={rsi5.mean():.1f}, min={rsi5.min():.1f}, max={rsi5.max():.1f}")
print(f"15m Stoch: mean={stoch.mean():.1f}, min={stoch.min():.1f}, max={stoch.max():.1f}")
print(f"RSI14 >70: {(rsi14>70).sum()}/{len(rsi14)} ({(rsi14>70).mean()*100:.1f}%)")
print(f"RSI14 <30: {(rsi14<30).sum()}/{len(rsi14)} ({(rsi14<30).mean()*100:.1f}%)")
print(f"RSI14 >80: {(rsi14>80).sum()}/{len(rsi14)} ({(rsi14>80).mean()*100:.1f}%)")
print(f"RSI14 <20: {(rsi14<20).sum()}/{len(rsi14)} ({(rsi14<20).mean()*100:.1f}%)")

def run_scenario(name, filter_fn):
    """Run backtest with custom 15m OB/OS filter.
    filter_fn(trend_15m_bar, signal_side) -> True=BLOCK, False=ALLOW
    """
    from strategy import detect_entry, detect_trend
    from indicators import add_indicators as _add_ind
    import pandas as pd
    
    cfg = base.copy()
    df_1m = df_entry.copy()
    df_15m = df_trend.copy()
    
    ema_fast = cfg.get('ema_fast', 5)
    ema_mid = cfg.get('ema_mid', 10) 
    ema_slow = cfg.get('ema_slow', 20)
    bb_period = cfg.get('bb_period', 20)
    bb_std = cfg.get('bb_std', 2.0)
    tp_factor = cfg.get('tp_factor', 1.0)
    sl_factor = cfg.get('sl_factor', 0.5)
    min_rr = cfg.get('min_rr_ratio', 1.5)
    cooldown_bars = cfg.get('cooldown', 60)
    min_ema_spread = cfg.get('min_ema_spread', 0.15)
    min_adx = cfg.get('min_adx', 20)
    
    df_1m_ind = _add_ind(df_1m, ema_fast, ema_mid, ema_slow, bb_period, bb_std)
    df_15m_ind = _add_ind(df_15m, ema_fast, ema_mid, ema_slow, bb_period, bb_std)
    
    # Pre-compute trends
    trend_cache = {}
    bar_cache = {}
    for i in range(21, len(df_15m_ind)):
        window = df_15m_ind.iloc[:i + 1]
        trend = detect_trend(window, min_ema_spread, min_adx=min_adx)
        t = df_15m_ind.iloc[i]['time']
        trend_cache[t] = trend
        bar_cache[t] = df_15m_ind.iloc[i]
    
    times_15m = sorted(trend_cache.keys())
    
    def get_trend_at(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        return trend_cache[times_15m[idx]] if idx >= 0 else "NEUTRAL"
    
    def get_15m_bar_at(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        return bar_cache[times_15m[idx]] if idx >= 0 else None
    
    lookback = max(30, bb_period + 5)
    trades = []
    in_position = False
    position = None
    half_closed = False
    cooldown_until = 0
    blocked = 0
    
    for i in range(lookback, len(df_1m_ind)):
        bar = df_1m_ind.iloc[i]
        ts = bar['time']
        
        if in_position and position:
            high = bar['high']
            low = bar['low']
            entry = position['entry']
            half_tp = entry + (position['tp'] - entry) * 0.5
            
            if position['side'] == 'LONG':
                if low <= position['sl']:
                    if half_closed:
                        pnl_pct = position.get('pnl_half', 0)
                        position['result'] = 'HALF_TP'
                    else:
                        pnl_pct = ((position['sl'] - entry) / entry) * 100
                        position['result'] = 'SL'
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False
                    cooldown_until = i + cooldown_bars; position = None
                    continue
                if not half_closed and high >= half_tp:
                    position['pnl_half'] = ((half_tp - entry) / entry) * 100 * 0.5
                    position['sl'] = entry; half_closed = True
                if high >= position['tp']:
                    if half_closed:
                        pnl_pct = position['pnl_half'] + ((position['tp'] - entry) / entry) * 100 * 0.5
                    else:
                        pnl_pct = ((position['tp'] - entry) / entry) * 100
                    position['pnl_pct'] = pnl_pct; position['result'] = 'TP'
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False
                    cooldown_until = i + cooldown_bars; position = None
                    continue
            else:  # SHORT
                if high >= position['sl']:
                    if half_closed:
                        pnl_pct = position.get('pnl_half', 0)
                        position['result'] = 'HALF_TP'
                    else:
                        pnl_pct = ((entry - position['sl']) / entry) * 100
                        position['result'] = 'SL'
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False
                    cooldown_until = i + cooldown_bars; position = None
                    continue
                if not half_closed and low <= half_tp:
                    position['pnl_half'] = ((entry - half_tp) / entry) * 100 * 0.5
                    position['sl'] = entry; half_closed = True
                if low <= position['tp']:
                    if half_closed:
                        pnl_pct = position['pnl_half'] + ((entry - position['tp']) / entry) * 100 * 0.5
                    else:
                        pnl_pct = ((entry - position['tp']) / entry) * 100
                    position['pnl_pct'] = pnl_pct; position['result'] = 'TP'
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False; half_closed = False
                    cooldown_until = i + cooldown_bars; position = None
                    continue
        
        if in_position or i < cooldown_until:
            continue
        
        trend = get_trend_at(ts)
        
        window = df_1m_ind.iloc[max(0, i - lookback):i + 1].copy().reset_index(drop=True)
        signal = detect_entry(window, trend, tp_factor, sl_factor, min_rr,
                              use_macd_filter=cfg.get('use_macd_filter', False),
                              use_willr_filter=cfg.get('use_willr_filter', False),
                              use_atr_filter=cfg.get('use_atr_filter', True),
                              use_rsi5_filter=cfg.get('use_rsi5_filter', True),
                              rsi5_long_min=cfg.get('rsi5_long_min', 52),
                              rsi5_short_max=cfg.get('rsi5_short_max', 48),
                              min_atr_pct=cfg.get('min_atr_pct', 0.1),
                              min_confluence=cfg.get('min_confluence', 2),
                              use_stoch_filter=cfg.get('use_stoch_filter', True))
        
        if signal:
            # Apply 15m OB/OS filter
            bar_15m = get_15m_bar_at(ts)
            if bar_15m is not None and filter_fn(bar_15m, signal.side):
                blocked += 1
                continue
            
            position = {
                'side': signal.side, 'entry': signal.entry_price,
                'tp': signal.take_profit, 'sl': signal.stop_loss,
                'entry_time': ts, 'trend': trend, 'reason': signal.reason,
                'score': signal.score
            }
            in_position = True
            half_closed = False
    
    total = len(trades)
    wins = sum(1 for t in trades if t.get('pnl_pct', 0) > 0)
    wr = wins/total*100 if total > 0 else 0
    pnl = sum(t.get('pnl_pct', 0) for t in trades)
    gross_w = sum(t['pnl_pct'] for t in trades if t['pnl_pct'] > 0)
    gross_l = abs(sum(t['pnl_pct'] for t in trades if t['pnl_pct'] <= 0))
    pf = gross_w / gross_l if gross_l > 0 else float('inf')
    cum = 0; dd = 0; peak = 0
    for t in trades:
        cum += t.get('pnl_pct', 0)
        peak = max(peak, cum); dd = max(dd, peak - cum)
    
    return total, wins, wr, pnl, pf, dd, blocked

# ─── Scenarios ──────────────────────────────────────────────
scenarios = [
    ("Baseline (no OB/OS)",
     lambda bar, side: False),
    
    ("RSI14>70+Stoch>80 (old)",
     lambda bar, side: (side=="LONG" and bar.get('rsi',50)>70 and bar.get('stoch_k',50)>80) or
                       (side=="SHORT" and bar.get('rsi',50)<30 and bar.get('stoch_k',50)<20)),
    
    ("RSI14>85+Stoch>80",
     lambda bar, side: (side=="LONG" and bar.get('rsi',50)>85 and bar.get('stoch_k',50)>80) or
                       (side=="SHORT" and bar.get('rsi',50)<15 and bar.get('stoch_k',50)<20)),

    ("RSI14>80+Stoch>80",
     lambda bar, side: (side=="LONG" and bar.get('rsi',50)>80 and bar.get('stoch_k',50)>80) or
                       (side=="SHORT" and bar.get('rsi',50)<20 and bar.get('stoch_k',50)<20)),

    ("RSI14>85 only",
     lambda bar, side: (side=="LONG" and bar.get('rsi',50)>85) or
                       (side=="SHORT" and bar.get('rsi',50)<15)),
]

print(f"\n{'='*90}")
print("15m TIMEFRAME OB/OS BLOCKER TEST")
print(f"{'='*90}")

results = []
for name, fn in scenarios:
    try:
        total, wins, wr, pnl, pf, dd, blocked = run_scenario(name, fn)
        results.append((name, total, wins, wr, pnl, pf, dd, blocked))
        print(f"  {name}: T={total} W={wins} WR={wr:.1f}% PnL={pnl:+.3f}% PF={pf:.2f} Blocked={blocked}")
    except Exception as e:
        print(f"  {name}: ERROR - {e}")
        import traceback; traceback.print_exc()

print(f"\n{'='*90}")
print(f"{'Scenario':<28} {'Trades':>6} {'WR%':>6} {'PnL%':>10} {'PF':>6} {'MaxDD%':>8} {'Blocked':>7}")
print(f"{'─'*28} {'─'*6} {'─'*6} {'─'*10} {'─'*6} {'─'*8} {'─'*7}")
for name, total, wins, wr, pnl, pf, dd, blocked in results:
    print(f"{name:<28} {total:>6} {wr:>5.1f}% {pnl:>+9.3f}% {pf:>6.2f} {dd:>7.3f}% {blocked:>7}")
print(f"{'='*90}")
