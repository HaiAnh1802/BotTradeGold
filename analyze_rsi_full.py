"""Phân tích RSI periods phổ biến cho vàng (NTA hay dùng)."""
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators, calculate_rsi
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

# Thêm RSI periods phổ biến cho gold trading
# RSI 2  - Larry Connors (mean reversion scalping)
# RSI 5  - Ultra short term
# RSI 7  - Forex/Gold scalping phổ biến
# RSI 9  - Short-term gold traders
# RSI 10 - Phổ biến châu Á
# RSI 14 - Welles Wilder (standard)
# RSI 21 - Medium term, swing traders
# RSI 25 - Constance Brown's gold approach
rsi_periods = [2, 3, 5, 7, 9, 10, 14, 21, 25]
for p in rsi_periods:
    col = f'rsi{p}'
    if col not in df_1m_ind.columns:
        df_1m_ind[col] = calculate_rsi(df_1m_ind['close'], p)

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

# Simulate trades with minimal filters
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
                          min_ema_spread_entry=0, min_bb_width=0,
                          use_macd_filter=False, use_rsi_filter=False,
                          use_candle_filter=False, use_volume_filter=False,
                          use_multi_rsi_filter=False,
                          require_entry_ema_align=False, min_confluence=1)

    if signal:
        last_bar = df_1m_ind.iloc[i]
        pos = {
            'side': signal.side, 'entry': signal.entry_price,
            'tp': signal.take_profit, 'sl': signal.stop_loss,
        }
        for p in rsi_periods:
            pos[f'rsi{p}'] = last_bar.get(f'rsi{p}', None)
        position = pos
        in_position = True

df = pd.DataFrame(results)
df['win'] = df['result'].isin(['TP', 'HALF_TP'])

print("=" * 70)
print("  PHÂN TÍCH RSI PERIODS PHỔ BIẾN CHO GOLD (1m timeframe)")
print("  RSI periods NTA hay dùng: 2, 3, 5, 7, 9, 10, 14, 21, 25")
print("=" * 70)
print(f"\n  Base: {len(df)} trades, WR={df.win.mean()*100:.1f}%")
print(f"  LONG: {len(df[df.side=='LONG'])} trades, SHORT: {len(df[df.side=='SHORT'])} trades")

# Test each RSI period individually
for side in ['LONG', 'SHORT']:
    subset = df[df['side'] == side]
    base_wr = subset.win.mean() * 100
    print(f"\n{'='*70}")
    print(f"  {side} — Base WR: {base_wr:.1f}% ({len(subset)} trades)")
    print(f"{'='*70}")

    print(f"\n  {'RSI':>6} | {'Ngưỡng':>8} | {'Trades':>6} | {'WR':>6} | {'Delta':>7} | Ghi chú")
    print(f"  {'-'*6}-+-{'-'*8}-+-{'-'*6}-+-{'-'*6}-+-{'-'*7}-+-{'-'*20}")

    for p in rsi_periods:
        col = f'rsi{p}'
        sub = subset.dropna(subset=[col])
        if len(sub) < 10:
            continue

        # Test various thresholds
        if side == 'LONG':
            thresholds = [(t, f'>{t}') for t in [30, 35, 40, 45, 50, 55, 60, 65, 70]]
        else:
            thresholds = [(t, f'<{t}') for t in [70, 65, 60, 55, 50, 45, 40, 35, 30]]

        best_wr = base_wr
        best_label = ""
        best_n = 0

        for val, label in thresholds:
            if side == 'LONG':
                passed = sub[sub[col] > val]
            else:
                passed = sub[sub[col] < val]

            if len(passed) >= 10:
                wr = passed.win.mean() * 100
                if wr > best_wr and (wr - base_wr) >= 2.0:
                    best_wr = wr
                    best_label = label
                    best_n = len(passed)

        if best_label:
            delta = best_wr - base_wr
            note = ""
            if delta >= 8: note = "⭐ RẤT TỐT"
            elif delta >= 5: note = "✅ TỐT"
            elif delta >= 3: note = "👍 Khá"
            elif delta >= 2: note = "🔶 Nhẹ"
            print(f"  RSI{p:>2} | {best_label:>8} | {best_n:>6} | {best_wr:>5.1f}% | {delta:>+6.1f}% | {note}")
        else:
            print(f"  RSI{p:>2} | {'—':>8} | {'—':>6} | {'—':>6} | {'—':>7} | ❌ Không giúp")

# Detailed breakdown for promising RSIs
print(f"\n{'='*70}")
print(f"  CHI TIẾT CÁC RSI HIỆU QUẢ NHẤT")
print(f"{'='*70}")

for side in ['LONG', 'SHORT']:
    subset = df[df['side'] == side]
    base_wr = subset.win.mean() * 100
    print(f"\n  --- {side} (base WR={base_wr:.1f}%) ---")

    for p in rsi_periods:
        col = f'rsi{p}'
        sub = subset.dropna(subset=[col])

        # Check if this RSI has any value
        has_value = False
        if side == 'LONG':
            for t in [30, 35, 40, 45, 50, 55, 60, 65, 70]:
                passed = sub[sub[col] > t]
                if len(passed) >= 10:
                    wr = passed.win.mean() * 100
                    if wr - base_wr >= 3:
                        has_value = True
                        break
        else:
            for t in [70, 65, 60, 55, 50, 45, 40, 35, 30]:
                passed = sub[sub[col] < t]
                if len(passed) >= 10:
                    wr = passed.win.mean() * 100
                    if wr - base_wr >= 3:
                        has_value = True
                        break

        if not has_value:
            continue

        print(f"\n  RSI{p}:")
        wins = sub[sub.win]
        losses = sub[~sub.win]
        print(f"    Win  mean={wins[col].mean():.1f}, median={wins[col].median():.1f}")
        print(f"    Lose mean={losses[col].mean():.1f}, median={losses[col].median():.1f}")

        if side == 'LONG':
            for t in [30, 35, 40, 45, 50, 55, 60, 65, 70]:
                passed = sub[sub[col] > t]
                if len(passed) >= 8:
                    wr = passed.win.mean() * 100
                    delta = wr - base_wr
                    marker = " <<<" if delta >= 5 else ""
                    print(f"    >{t}: {len(passed):3d} trades, WR={wr:.1f}% ({delta:+.1f}%){marker}")
        else:
            for t in [70, 65, 60, 55, 50, 45, 40, 35, 30]:
                passed = sub[sub[col] < t]
                if len(passed) >= 8:
                    wr = passed.win.mean() * 100
                    delta = wr - base_wr
                    marker = " <<<" if delta >= 5 else ""
                    print(f"    <{t}: {len(passed):3d} trades, WR={wr:.1f}% ({delta:+.1f}%){marker}")

# Combined best RSI for each side
print(f"\n{'='*70}")
print(f"  TỔ HỢP 2 RSI TỐT NHẤT (min 15 trades)")
print(f"{'='*70}")
for side in ['LONG', 'SHORT']:
    subset = df[df['side'] == side]
    base_wr = subset.win.mean() * 100
    print(f"\n  {side} (base WR={base_wr:.1f}%):")

    combos = []
    for p1 in rsi_periods:
        for p2 in rsi_periods:
            if p2 <= p1:
                continue
            c1, c2 = f'rsi{p1}', f'rsi{p2}'
            sub = subset.dropna(subset=[c1, c2])
            if side == 'LONG':
                for t1 in [40, 45, 50, 55, 60]:
                    for t2 in [40, 45, 50, 55, 60]:
                        passed = sub[(sub[c1] > t1) & (sub[c2] > t2)]
                        if len(passed) >= 15:
                            wr = passed.win.mean() * 100
                            if wr - base_wr >= 3:
                                combos.append((wr, len(passed), f"RSI{p1}>{t1} & RSI{p2}>{t2}"))
            else:
                for t1 in [60, 55, 50, 45, 40]:
                    for t2 in [60, 55, 50, 45, 40]:
                        passed = sub[(sub[c1] < t1) & (sub[c2] < t2)]
                        if len(passed) >= 15:
                            wr = passed.win.mean() * 100
                            if wr - base_wr >= 3:
                                combos.append((wr, len(passed), f"RSI{p1}<{t1} & RSI{p2}<{t2}"))

    combos.sort(key=lambda x: (-x[0], -x[1]))
    if combos:
        for wr, n, label in combos[:8]:
            print(f"    {label}: {n} trades, WR={wr:.1f}% ({wr-base_wr:+.1f}%)")
    else:
        print(f"    Không có tổ hợp nào hiệu quả đủ (>= +3% WR)")
