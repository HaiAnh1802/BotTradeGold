"""
Test new filters one by one — with multiple confluence levels (3, 4, 5).
Each filter is tested as an EXTRA layer on top of current baseline.
"""
import json, sys, os, numpy as np, pandas as pd
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators, calculate_ema, calculate_rsi, calculate_williams_r
from strategy import detect_trend, detect_entry

# ── Load data ──────────────────────────────────────────────
print("Loading data...")
df1 = pd.read_csv("cache_data/XAUT_USDT_1m.csv")
df15 = pd.read_csv("cache_data/XAUT_USDT_15m.csv")
for df in [df1, df15]:
    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df['_dow'] = pd.to_datetime(df['time'], unit='s').dt.dayofweek
df1 = df1[df1['_dow'] < 5].drop(columns=['_dow']).reset_index(drop=True)
df15 = df15[df15['_dow'] < 5].drop(columns=['_dow']).reset_index(drop=True)

print("Computing indicators...")
df1i = add_indicators(df1, 5, 10, 20, 20, 2.0)
df15i = add_indicators(df15, 5, 10, 20, 20, 2.0)

# ── Add extra indicators ──────────────────────────────────

# 1. Keltner Channel -> BB Squeeze
kc_period = 20; kc_mult = 1.5
kc_mid = calculate_ema(df1i['close'], kc_period)
tr = pd.concat([df1i['high'] - df1i['low'],
                (df1i['high'] - df1i['close'].shift(1)).abs(),
                (df1i['low'] - df1i['close'].shift(1)).abs()], axis=1).max(axis=1)
kc_atr = tr.ewm(span=kc_period, adjust=False).mean()
df1i['kc_upper'] = kc_mid + kc_atr * kc_mult
df1i['kc_lower'] = kc_mid - kc_atr * kc_mult
df1i['bb_squeeze'] = (df1i['bb_upper'] < df1i['kc_upper']) & (df1i['bb_lower'] > df1i['kc_lower'])

# 2. RSI Divergence
def detect_rsi_divergence(df, rsi_col='rsi', lookback=20):
    result = pd.Series(0, index=df.index)
    rsi_vals = df[rsi_col].values
    lows = df['low'].values
    highs = df['high'].values
    for i in range(lookback, len(df)):
        wl = lows[i-lookback:i+1]
        wr = rsi_vals[i-lookback:i+1]
        if np.isnan(wr).any():
            continue
        slo = []
        for j in range(2, len(wl)-2):
            if wl[j] <= wl[j-1] and wl[j] <= wl[j-2] and wl[j] <= wl[j+1] and wl[j] <= wl[j+2]:
                slo.append((j, wl[j], wr[j]))
        if len(slo) >= 2:
            p, c = slo[-2], slo[-1]
            if c[1] < p[1] and c[2] > p[2] and (lookback - c[0]) <= 5:
                result.iloc[i] = 1
        wh = highs[i-lookback:i+1]
        shi = []
        for j in range(2, len(wh)-2):
            if wh[j] >= wh[j-1] and wh[j] >= wh[j-2] and wh[j] >= wh[j+1] and wh[j] >= wh[j+2]:
                shi.append((j, wh[j], wr[j]))
        if len(shi) >= 2:
            p, c = shi[-2], shi[-1]
            if c[1] > p[1] and c[2] < p[2] and (lookback - c[0]) <= 5:
                result.iloc[i] = -1
    return result

print("Computing RSI divergence...")
df1i['rsi_div'] = detect_rsi_divergence(df1i, 'rsi', 20)

# 3. Stochastic
lo_lo = df1i['low'].rolling(14).min()
hi_hi = df1i['high'].rolling(14).max()
raw_k = 100 * (df1i['close'] - lo_lo) / (hi_hi - lo_lo).replace(0, np.nan)
df1i['stoch_k'] = raw_k.rolling(3).mean()
df1i['stoch_d'] = df1i['stoch_k'].rolling(3).mean()

# 4. Triple WPR
df1i['willr_fast'] = calculate_williams_r(df1i, 8)
df1i['willr_med'] = calculate_williams_r(df1i, 21)
df1i['willr_slow'] = calculate_williams_r(df1i, 55)

# 5. Volume ratio
df1i['vol_ratio'] = df1i['volume'] / df1i['vol_ma']

# ── Pre-compute 15m trend ─────────────────────────────────
print("Computing 15m trends...")
tc = {}
for i in range(21, len(df15i)):
    w = df15i.iloc[:i + 1]
    tc[df15i.iloc[i]['time']] = detect_trend(w, 0.15, min_adx=20)
t15 = np.array(sorted(tc.keys()))

# ── Backtest engine ────────────────────────────────────────
def run_test(label, min_conf, extra_filter_fn=None):
    skip = [3, 4, 7]; cd = 60; lb = 35
    trades = []; pos = None; half = False; cd_until = 0; blocked = 0

    for i in range(lb, len(df1i)):
        bar = df1i.iloc[i]; ts = bar['time']
        if pos:
            h, l, e = bar['high'], bar['low'], pos['entry']
            if pos['side'] == 'LONG':
                htp = e + (pos['tp'] - e) * 0.5
                if l <= pos['sl']:
                    pnl = pos.get('ph', 0) if half else (pos['sl'] - e) / e * 100
                    trades.append(pnl); pos = None; half = False; cd_until = i + cd; continue
                if not half and h >= htp:
                    pos['ph'] = (htp - e) / e * 100 * 0.5; pos['sl'] = e; half = True
                if h >= pos['tp']:
                    pnl = pos['ph'] + (pos['tp'] - e) / e * 100 * 0.5 if half else (pos['tp'] - e) / e * 100
                    trades.append(pnl); pos = None; half = False; cd_until = i + cd; continue
            else:
                htp = e - (e - pos['tp']) * 0.5
                if h >= pos['sl']:
                    pnl = pos.get('ph', 0) if half else (e - pos['sl']) / e * 100
                    trades.append(pnl); pos = None; half = False; cd_until = i + cd; continue
                if not half and l <= htp:
                    pos['ph'] = (e - htp) / e * 100 * 0.5; pos['sl'] = e; half = True
                if l <= pos['tp']:
                    pnl = pos['ph'] + (e - pos['tp']) / e * 100 * 0.5 if half else (e - pos['tp']) / e * 100
                    trades.append(pnl); pos = None; half = False; cd_until = i + cd; continue
        if pos or i < cd_until:
            continue
        if datetime.fromtimestamp(ts).hour in skip:
            continue
        idx = np.searchsorted(t15, ts, side='right') - 1
        trend = tc[t15[idx]] if idx >= 0 else 'NEUTRAL'
        w = df1i.iloc[max(0, i - lb):i + 1].copy().reset_index(drop=True)
        sig = detect_entry(w, trend,
            tp_factor=1.0, sl_factor=0.5, min_rr=1.5,
            min_ema_spread_entry=0, min_bb_width=0,
            use_macd_filter=False, use_willr_filter=True,
            use_atr_filter=True, use_rsi5_filter=True,
            rsi5_long_min=57, rsi5_short_max=45,
            min_atr_pct=0.10, require_entry_ema_align=False,
            min_confluence=min_conf, willr_low=-85, willr_high=-15)
        if sig:
            if extra_filter_fn and not extra_filter_fn(df1i.iloc[i], sig.side):
                blocked += 1
                continue
            pos = {'side': sig.side, 'entry': sig.entry_price,
                   'tp': sig.take_profit, 'sl': sig.stop_loss}
            half = False

    n = len(trades)
    if n == 0:
        return {'label': label, 'conf': min_conf, 'trades': 0, 'wr': 0, 'pnl': 0, 'pf': 0, 'dd': 0, 'blocked': blocked}
    w = sum(1 for t in trades if t > 0)
    pnl = sum(trades)
    gp = sum(t for t in trades if t > 0)
    gl = abs(sum(t for t in trades if t < 0))
    eq = pk = dd = 0
    for t in trades:
        eq += t; pk = max(pk, eq); dd = max(dd, pk - eq)
    pf = gp / gl if gl > 0 else 99
    return {'label': label, 'conf': min_conf, 'trades': n, 'wr': w/n*100, 'pnl': pnl, 'pf': pf, 'dd': dd, 'blocked': blocked}


# ═══════════════════════════════════════════════════════════════
# DEFINE FILTERS
# ═══════════════════════════════════════════════════════════════

filters = {
    "BASELINE": None,

    "BB Squeeze block": lambda bar, side: not bar.get('bb_squeeze', False),

    "RSI Div block counter": lambda bar, side: not (
        (side == 'LONG' and bar.get('rsi_div', 0) == -1) or
        (side == 'SHORT' and bar.get('rsi_div', 0) == 1)
    ),

    "Stoch K/D aligned": lambda bar, side: (
        (pd.isna(bar.get('stoch_k')) or pd.isna(bar.get('stoch_d'))) or
        (side == 'LONG' and bar['stoch_k'] > bar['stoch_d']) or
        (side == 'SHORT' and bar['stoch_k'] < bar['stoch_d'])
    ),

    "Stoch not extreme": lambda bar, side: (
        pd.isna(bar.get('stoch_k')) or
        (side == 'LONG' and bar['stoch_k'] < 80) or
        (side == 'SHORT' and bar['stoch_k'] > 20)
    ),

    "Triple WPR 2/3 healthy": lambda bar, side: (
        pd.isna(bar.get('willr_fast')) or
        sum(1 for w in [bar.get('willr_fast',-50), bar.get('willr_med',-50), bar.get('willr_slow',-50)]
            if not pd.isna(w) and -85 < w < -15) >= 2
    ),

    "WPR Slow(55) trend": lambda bar, side: (
        pd.isna(bar.get('willr_slow')) or
        (side == 'LONG' and bar['willr_slow'] > -70) or
        (side == 'SHORT' and bar['willr_slow'] < -30)
    ),

    "Vol > 0.8x MA": lambda bar, side: (
        pd.isna(bar.get('vol_ratio')) or bar.get('vol_ratio', 1) > 0.8
    ),

    "Vol > 1.0x MA": lambda bar, side: (
        pd.isna(bar.get('vol_ratio')) or bar.get('vol_ratio', 1) > 1.0
    ),

    "Vol > 1.2x MA": lambda bar, side: (
        pd.isna(bar.get('vol_ratio')) or bar.get('vol_ratio', 1) > 1.2
    ),
}

# ═══════════════════════════════════════════════════════════════
# RUN ALL TESTS
# ═══════════════════════════════════════════════════════════════
CONF_LEVELS = [3, 4, 5]

print(f"\n{'='*120}")
print(f"  TEST: {len(filters)} filters x {len(CONF_LEVELS)} confluence = {len(filters)*len(CONF_LEVELS)} tests")
print(f"  Base config: WillR=ON[-85,-15], RSI5=ON(57/45), ATR=ON(0.10%), MACD=OFF, EMA_align=OFF")
print(f"{'='*120}\n")

results = []
total_tests = len(filters) * len(CONF_LEVELS)
done = 0

for fname, ffn in filters.items():
    for conf in CONF_LEVELS:
        done += 1
        r = run_test(fname, conf, ffn)
        results.append(r)
        wr_s = f"{r['wr']:.1f}%" if r['trades'] > 0 else "N/A"
        pnl_s = f"{r['pnl']:+.2f}%" if r['trades'] > 0 else "N/A"
        print(f"  [{done:2d}/{total_tests}] C={conf} {fname:28s} T={r['trades']:3d} WR={wr_s:>6s} PnL={pnl_s:>8s} PF={r['pf']:.2f} DD={r['dd']:.2f}% blk={r['blocked']}")

# ═══════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*120}")
print(f"  SUMMARY: Filter x Confluence")
print(f"{'='*120}")
print(f"  {'Filter':28s} | {'Confluence=3':>22s} | {'Confluence=4':>22s} | {'Confluence=5':>22s}")
print(f"  {'':28s} | {'Trades/WR%/PnL%/PF':>22s} | {'Trades/WR%/PnL%/PF':>22s} | {'Trades/WR%/PnL%/PF':>22s}")
print(f"  {'-'*28}-+-{'-'*22}-+-{'-'*22}-+-{'-'*22}")

for fname in filters:
    cols = []
    for conf in CONF_LEVELS:
        r = next((x for x in results if x['label'] == fname and x['conf'] == conf), None)
        if r and r['trades'] > 0:
            cols.append(f"{r['trades']:3d}/{r['wr']:5.1f}/{r['pnl']:+6.2f}/{r['pf']:.2f}")
        else:
            cols.append(f"  0/  N/A/   N/A/ N/A")
    print(f"  {fname:28s} | {cols[0]:>22s} | {cols[1]:>22s} | {cols[2]:>22s}")

# ═══════════════════════════════════════════════════════════════
# TOP RESULTS
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*120}")
print(f"  TOP 10 BY WIN RATE (min 15 trades)")
print(f"{'='*120}")

baseline_c4 = next((r for r in results if r['label'] == 'BASELINE' and r['conf'] == 4), None)
base_wr = baseline_c4['wr'] if baseline_c4 else 0

valid = [r for r in results if r['trades'] >= 15]
by_wr = sorted(valid, key=lambda x: (x['wr'], x['pnl']), reverse=True)[:10]

for i, r in enumerate(by_wr, 1):
    diff = r['wr'] - base_wr
    star = " ***" if r['label'] != 'BASELINE' and diff > 0 else ""
    print(f"  #{i:2d} C={r['conf']} {r['label']:28s} T={r['trades']:3d} WR={r['wr']:5.1f}% PnL={r['pnl']:+7.2f}% PF={r['pf']:.2f} DD={r['dd']:.2f}% | vs C4 base: {diff:+.1f}%{star}")

print(f"\n  TOP 5 BY PNL (min 15 trades)")
by_pnl = sorted(valid, key=lambda x: x['pnl'], reverse=True)[:5]
for i, r in enumerate(by_pnl, 1):
    print(f"  #{i:2d} C={r['conf']} {r['label']:28s} T={r['trades']:3d} WR={r['wr']:5.1f}% PnL={r['pnl']:+7.2f}% PF={r['pf']:.2f}")

print(f"\n  TOP 5 BY PROFIT FACTOR (min 15 trades)")
by_pf = sorted(valid, key=lambda x: x['pf'], reverse=True)[:5]
for i, r in enumerate(by_pf, 1):
    print(f"  #{i:2d} C={r['conf']} {r['label']:28s} T={r['trades']:3d} WR={r['wr']:5.1f}% PnL={r['pnl']:+7.2f}% PF={r['pf']:.2f}")
