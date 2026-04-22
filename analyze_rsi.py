"""Phân tích RSI 6/12/24 từ data thật để tìm ngưỡng tối ưu."""
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators
from strategy import detect_trend, detect_entry

# Load cached data
df_1m = pd.read_csv('cache_data/XAUT_USDT_1m.csv')
df_15m = pd.read_csv('cache_data/XAUT_USDT_15m.csv')
for c in ['open','high','low','close','volume']:
    df_1m[c] = pd.to_numeric(df_1m[c], errors='coerce')
    df_15m[c] = pd.to_numeric(df_15m[c], errors='coerce')
df_1m['time'] = pd.to_numeric(df_1m['time'], errors='coerce')
df_15m['time'] = pd.to_numeric(df_15m['time'], errors='coerce')

df_1m_ind = add_indicators(df_1m, 5, 10, 20, 20, 2.0)
df_15m_ind = add_indicators(df_15m, 5, 10, 20, 20, 2.0)

# Build trend cache
trend_cache = {}
for i in range(21, len(df_15m_ind)):
    w = df_15m_ind.iloc[:i+1]
    trend = detect_trend(w, 0.15, min_adx=20.0)
    trend_cache[df_15m_ind.iloc[i]['time']] = trend
times_15m = sorted(trend_cache.keys())

def get_trend_at(ts):
    idx = np.searchsorted(times_15m, ts, side='right') - 1
    if idx < 0: return 'NEUTRAL'
    return trend_cache[times_15m[idx]]

# Simulate trades with minimal filters to collect RSI at entries
lookback = 30
results = []
in_position = False
cooldown_until = 0
position = None
half_closed = False

for i in range(lookback, len(df_1m_ind)):
    bar = df_1m_ind.iloc[i]
    ts = bar['time']

    if in_position and position:
        high, low = bar['high'], bar['low']
        entry = position['entry']
        if position['side'] == 'LONG':
            half_tp = entry + (position['tp'] - entry) * 0.5
            if low <= position['sl']:
                result = 'HALF_TP' if half_closed else 'SL'
                results.append({**position, 'result': result})
                in_position = False; half_closed = False; cooldown_until = i + 60; position = None; continue
            if not half_closed and high >= half_tp:
                position['sl'] = entry; half_closed = True
            if high >= position['tp']:
                results.append({**position, 'result': 'TP'})
                in_position = False; half_closed = False; cooldown_until = i + 60; position = None; continue
        else:
            half_tp = entry - (entry - position['tp']) * 0.5
            if high >= position['sl']:
                result = 'HALF_TP' if half_closed else 'SL'
                results.append({**position, 'result': result})
                in_position = False; half_closed = False; cooldown_until = i + 60; position = None; continue
            if not half_closed and low <= half_tp:
                position['sl'] = entry; half_closed = True
            if low <= position['tp']:
                results.append({**position, 'result': 'TP'})
                in_position = False; half_closed = False; cooldown_until = i + 60; position = None; continue

    if in_position or i < cooldown_until:
        continue

    trend = get_trend_at(ts)
    window = df_1m_ind.iloc[max(0, i-lookback):i+1].copy().reset_index(drop=True)
    signal = detect_entry(window, trend, 1.0, 0.5, 1.5,
                          use_macd_filter=False, use_rsi_filter=False,
                          use_candle_filter=False, use_volume_filter=False,
                          use_multi_rsi_filter=False,
                          min_confluence=1)

    if signal:
        last_bar = df_1m_ind.iloc[i]
        position = {
            'side': signal.side, 'entry': signal.entry_price,
            'tp': signal.take_profit, 'sl': signal.stop_loss,
            'rsi6': last_bar.get('rsi6', None),
            'rsi12': last_bar.get('rsi12', None),
            'rsi24': last_bar.get('rsi24', None),
            'rsi14': last_bar.get('rsi', None),
        }
        in_position = True

df = pd.DataFrame(results)
df['win'] = df['result'].isin(['TP', 'HALF_TP'])
print(f"Total trades (no filters): {len(df)}")
print(f"Win: {df.win.sum()}, Lose: {(~df.win).sum()}, Base WR: {df.win.mean()*100:.1f}%")
print()

# Analyze RSI distribution
for rsi_col in ['rsi6', 'rsi12', 'rsi24']:
    print(f"{'='*60}")
    print(f"  {rsi_col.upper()}")
    print(f"{'='*60}")
    for side in ['LONG', 'SHORT']:
        subset = df[df['side'] == side].dropna(subset=[rsi_col])
        wins = subset[subset['win']]
        losses = subset[~subset['win']]
        print(f"\n  {side} ({len(subset)} trades, WR={subset.win.mean()*100:.1f}%):")
        print(f"    Win  : mean={wins[rsi_col].mean():.1f}, median={wins[rsi_col].median():.1f}, "
              f"P25={wins[rsi_col].quantile(0.25):.1f}, P75={wins[rsi_col].quantile(0.75):.1f}")
        print(f"    Lose : mean={losses[rsi_col].mean():.1f}, median={losses[rsi_col].median():.1f}, "
              f"P25={losses[rsi_col].quantile(0.25):.1f}, P75={losses[rsi_col].quantile(0.75):.1f}")

        print(f"    --- Threshold WR ---")
        thresholds = [35, 40, 45, 50, 55, 60, 65]
        for thresh in thresholds:
            if side == 'LONG':
                passed = subset[subset[rsi_col] > thresh]
                label = f">{thresh}"
            else:
                mirror = 100 - thresh
                passed = subset[subset[rsi_col] < mirror]
                label = f"<{mirror}"
            if len(passed) >= 5:
                wr = passed['win'].mean() * 100
                delta = wr - subset.win.mean() * 100
                print(f"    {label:>5}: {len(passed):3d} trades, WR={wr:.1f}% ({delta:+.1f}%)")

# Multi-RSI combined analysis
print(f"\n{'='*60}")
print(f"  COMBINED MULTI-RSI ANALYSIS")
print(f"{'='*60}")
for side in ['LONG', 'SHORT']:
    subset = df[df['side'] == side].dropna(subset=['rsi6','rsi12','rsi24'])
    base_wr = subset.win.mean() * 100
    print(f"\n  {side} (base: {len(subset)} trades, WR={base_wr:.1f}%):")

    best_wr = 0
    best_combo = ""
    for t6 in [40, 45, 50, 55, 60]:
        for t12 in [40, 45, 50, 55, 60]:
            for t24 in [40, 45, 50, 55, 60]:
                if side == 'LONG':
                    passed = subset[(subset['rsi6'] > t6) & (subset['rsi12'] > t12) & (subset['rsi24'] > t24)]
                else:
                    passed = subset[(subset['rsi6'] < 100-t6) & (subset['rsi12'] < 100-t12) & (subset['rsi24'] < 100-t24)]
                if len(passed) >= 10:
                    wr = passed['win'].mean() * 100
                    if wr > best_wr:
                        best_wr = wr
                        if side == 'LONG':
                            best_combo = f"RSI6>{t6}, RSI12>{t12}, RSI24>{t24} => {len(passed)} trades, WR={wr:.1f}%"
                        else:
                            best_combo = f"RSI6<{100-t6}, RSI12<{100-t12}, RSI24<{100-t24} => {len(passed)} trades, WR={wr:.1f}%"

    print(f"    Best: {best_combo}")

    # Show top combos with enough trades
    print(f"    --- Top 5 combos (min 10 trades) ---")
    combos = []
    for t6 in [40, 45, 50, 55, 60]:
        for t12 in [40, 45, 50, 55, 60]:
            for t24 in [40, 45, 50, 55, 60]:
                if side == 'LONG':
                    passed = subset[(subset['rsi6'] > t6) & (subset['rsi12'] > t12) & (subset['rsi24'] > t24)]
                    label = f"R6>{t6} R12>{t12} R24>{t24}"
                else:
                    passed = subset[(subset['rsi6'] < 100-t6) & (subset['rsi12'] < 100-t12) & (subset['rsi24'] < 100-t24)]
                    label = f"R6<{100-t6} R12<{100-t12} R24<{100-t24}"
                if len(passed) >= 10:
                    wr = passed['win'].mean() * 100
                    combos.append((wr, len(passed), label))
    combos.sort(key=lambda x: (-x[0], -x[1]))
    for wr, n, label in combos[:5]:
        print(f"      {label}: {n} trades, WR={wr:.1f}% ({wr-base_wr:+.1f}%)")
