"""Phân tích xung đột giữa các filter — test từng filter riêng và tổ hợp."""
import pandas as pd
import numpy as np
import sys, os, itertools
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

from datetime import datetime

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

SKIP_HOURS = {3, 4, 7}

def run_sim(use_macd=False, use_rsi5=False, use_candle=False, 
            use_volume=False, use_ema_align=False, use_momentum=False,
            min_conf=1, use_session=True):
    """Run simulation with specific filter combination."""
    # Count how many filters are enabled (for max possible score)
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

        # Session filter
        if use_session:
            bar_hour = datetime.fromtimestamp(ts).hour
            if bar_hour in SKIP_HOURS:
                continue

        trend = get_trend_at(ts)
        window = df_1m_ind.iloc[max(0, i-lookback):i+1].copy().reset_index(drop=True)
        signal = detect_entry(window, trend, 1.0, 0.5, 1.5,
                              use_macd_filter=use_macd,
                              use_candle_filter=use_candle,
                              use_volume_filter=use_volume,
                              use_rsi5_filter=use_rsi5,
                              rsi5_long_min=55, rsi5_short_max=45,
                              min_confluence=min_conf)

        if signal:
            position = {
                'side': signal.side, 'entry': signal.entry_price,
                'tp': signal.take_profit, 'sl': signal.stop_loss,
            }
            in_position = True

    df = pd.DataFrame(results)
    if len(df) == 0:
        return 0, 0, 0, 0, 0
    df['win'] = df['result'].isin(['TP', 'HALF_TP'])
    wr = df.win.mean() * 100
    n = len(df)
    
    # Calc PnL
    pnl = 0
    for _, r in df.iterrows():
        entry = r['entry']
        if r['result'] == 'TP':
            if r['side'] == 'LONG':
                pnl += ((r['tp'] - entry) / entry) * 100
            else:
                pnl += ((entry - r['tp']) / entry) * 100
        elif r['result'] == 'HALF_TP':
            if r['side'] == 'LONG':
                half_tp = entry + (r['tp'] - entry) * 0.5
                pnl += ((half_tp - entry) / entry) * 100 * 0.5
            else:
                half_tp = entry - (entry - r['tp']) * 0.5
                pnl += ((entry - half_tp) / entry) * 100 * 0.5
        else:  # SL
            if r['side'] == 'LONG':
                pnl += ((r['sl'] - entry) / entry) * 100
            else:
                pnl += ((entry - r['sl']) / entry) * 100

    long_df = df[df.side == 'LONG']
    short_df = df[df.side == 'SHORT']
    long_wr = long_df.win.mean() * 100 if len(long_df) > 0 else 0
    short_wr = short_df.win.mean() * 100 if len(short_df) > 0 else 0
    
    return n, wr, pnl, long_wr, short_wr


# ══════════════════════════════════════════════════════════════
print("=" * 80)
print("  PHÂN TÍCH XUNG ĐỘT FILTER")
print("=" * 80)

# 1. Baseline — no filters, min_conf=1, with session
print("\n  ┌─── 1. BASELINE (không filter, chỉ session) ───┐")
n, wr, pnl, lwr, swr = run_sim(min_conf=1, use_session=True)
print(f"  │ {n} trades, WR={wr:.1f}%, PnL={pnl:+.3f}%, L={lwr:.1f}%, S={swr:.1f}%")
print(f"  └────────────────────────────────────────────────┘")
base_wr = wr

# 2. Each filter ALONE (only 1 filter on, min_conf=2)
print(f"\n  ┌─── 2. TỪNG FILTER RIÊNG (min_conf=2) ───────────────────┐")
print(f"  │ {'Filter':<12} {'Trades':>6} {'WR':>7} {'Δ WR':>7} {'PnL':>8} {'L_WR':>6} {'S_WR':>6} │")
print(f"  │ {'-'*12} {'-'*6} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*6} │")

filters = {
    'MACD':   dict(use_macd=True),
    'RSI5':   dict(use_rsi5=True),
    'Candle':  dict(use_candle=True),
    'Volume':  dict(use_volume=True),
    'EMA_Align':dict(use_ema_align=True),
}
# Note: Momentum is not a toggleable filter in detect_entry — it's always computed
# We test it by setting min_conf high enough

single_results = {}
for name, kwargs in filters.items():
    n, wr, pnl, lwr, swr = run_sim(**kwargs, min_conf=2, use_session=True)
    delta = wr - base_wr
    single_results[name] = (n, wr, pnl, lwr, swr)
    marker = "✅" if delta > 0 else "❌" if delta < -2 else "🔶"
    print(f"  │ {name:<12} {n:>6} {wr:>6.1f}% {delta:>+6.1f}% {pnl:>+7.3f}% {lwr:>5.1f}% {swr:>5.1f}% {marker} │")

print(f"  └──────────────────────────────────────────────────────────┘")

# 3. Pairwise — test every pair of 2 filters (min_conf=3)
print(f"\n  ┌─── 3. CẶP 2 FILTER (min_conf=3) ────────────────────────┐")
print(f"  │ {'Combo':<22} {'Trades':>6} {'WR':>7} {'Δ WR':>7} {'PnL':>8} │")
print(f"  │ {'-'*22} {'-'*6} {'-'*7} {'-'*7} {'-'*8} │")

filter_names = list(filters.keys())
pair_results = {}
for i, n1 in enumerate(filter_names):
    for n2 in filter_names[i+1:]:
        kwargs = {**filters[n1], **filters[n2]}
        n, wr, pnl, lwr, swr = run_sim(**kwargs, min_conf=3, use_session=True)
        combo_name = f"{n1}+{n2}"
        delta = wr - base_wr
        pair_results[combo_name] = (n, wr, pnl, lwr, swr)
        marker = "✅" if delta > 0 else "❌" if delta < -2 else "🔶"
        print(f"  │ {combo_name:<22} {n:>6} {wr:>6.1f}% {delta:>+6.1f}% {pnl:>+7.3f}% {marker} │")

print(f"  └──────────────────────────────────────────────────────────┘")

# 4. Current config — all filters on, min_conf=3
print(f"\n  ┌─── 4. CONFIG HIỆN TẠI (MACD+RSI5+Candle+Volume, conf=3) ┐")
n, wr, pnl, lwr, swr = run_sim(use_macd=True, use_rsi5=True, use_candle=True, 
                                 use_volume=True, use_ema_align=False,
                                 min_conf=3, use_session=True)
delta = wr - base_wr
print(f"  │ {n} trades, WR={wr:.1f}% (Δ{delta:+.1f}%), PnL={pnl:+.3f}%")
print(f"  │ LONG: {lwr:.1f}%, SHORT: {swr:.1f}%")
print(f"  └──────────────────────────────────────────────────────────┘")

# 5. Find conflicts — remove one filter at a time from current config
print(f"\n  ┌─── 5. BỎ TỪNG FILTER (từ config hiện tại) ──────────────┐")
print(f"  │ {'Bỏ filter':<12} {'Trades':>6} {'WR':>7} {'Δ vs All':>8} {'PnL':>8} {'Kết luận':>10} │")
print(f"  │ {'-'*12} {'-'*6} {'-'*7} {'-'*8} {'-'*8} {'-'*10} │")

current_wr = wr
current_pnl = pnl

# Remove MACD
for remove_name, test_kwargs in [
    ("MACD", dict(use_macd=False, use_rsi5=True, use_candle=True, use_volume=True)),
    ("RSI5", dict(use_macd=True, use_rsi5=False, use_candle=True, use_volume=True)),
    ("Candle", dict(use_macd=True, use_rsi5=True, use_candle=False, use_volume=True)),
    ("Volume", dict(use_macd=True, use_rsi5=True, use_candle=True, use_volume=False)),
]:
    n, wr, pnl, lwr, swr = run_sim(**test_kwargs, use_ema_align=False, min_conf=3, use_session=True)
    delta = wr - current_wr
    if delta > 1:
        conclusion = "🔴 CONFLICT"
    elif delta > 0:
        conclusion = "⚠️ Nhẹ"
    elif delta < -2:
        conclusion = "✅ CẦN GIỮ"
    else:
        conclusion = "🔶 Trung lập"
    print(f"  │ -{remove_name:<11} {n:>6} {wr:>6.1f}% {delta:>+7.1f}% {pnl:>+7.3f}% {conclusion:>10} │")

print(f"  └──────────────────────────────────────────────────────────┘")

# 6. Test min_confluence levels with all filters  
print(f"\n  ┌─── 6. MIN_CONFLUENCE LEVELS ─────────────────────────────┐")
print(f"  │ {'Conf':>4} {'Trades':>7} {'WR':>7} {'PnL':>8} {'L_WR':>6} {'S_WR':>6} │")
print(f"  │ {'-'*4} {'-'*7} {'-'*7} {'-'*8} {'-'*6} {'-'*6} │")
for conf in [1, 2, 3, 4, 5]:
    n, wr, pnl, lwr, swr = run_sim(use_macd=True, use_rsi5=True, use_candle=True, 
                                     use_volume=True, use_ema_align=False,
                                     min_conf=conf, use_session=True)
    marker = " <<<" if conf == 3 else ""
    print(f"  │ {conf:>4} {n:>7} {wr:>6.1f}% {pnl:>+7.3f}% {lwr:>5.1f}% {swr:>5.1f}%{marker} │")
print(f"  └──────────────────────────────────────────────────────────┘")

# 7. Check per-side conflicts
print(f"\n  ┌─── 7. LONG vs SHORT — FILTER ẢNH HƯỞNG TRÁI CHIỀU? ────┐")
print(f"  │ {'Filter':<12} {'L_delta':>8} {'S_delta':>8} {'Conflict?':>10} │")
print(f"  │ {'-'*12} {'-'*8} {'-'*8} {'-'*10} │")

# Base WRs
_, _, _, base_lwr, base_swr = run_sim(min_conf=1, use_session=True)

for name, kwargs in filters.items():
    _, _, _, lwr, swr = single_results[name]
    l_delta = lwr - base_lwr
    s_delta = swr - base_swr
    # Conflict: helps one side but hurts other
    if (l_delta > 2 and s_delta < -2) or (l_delta < -2 and s_delta > 2):
        conflict = "🔴 YES"
    elif (l_delta > 0 and s_delta < 0) or (l_delta < 0 and s_delta > 0):
        conflict = "⚠️ Nhẹ"
    else:
        conflict = "✅ OK"
    print(f"  │ {name:<12} {l_delta:>+7.1f}% {s_delta:>+7.1f}% {conflict:>10} │")

print(f"  └──────────────────────────────────────────────────────────┘")
