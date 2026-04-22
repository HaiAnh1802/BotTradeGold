"""Test BB direction/expansion filter for LONG/SHORT."""
import json, sys, os, numpy as np, pandas as pd
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators, calculate_ema, calculate_rsi, calculate_williams_r
from strategy import detect_trend, detect_entry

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

# Stochastic for stoch filter
lo_lo = df1i['low'].rolling(14).min()
hi_hi = df1i['high'].rolling(14).max()
raw_k = 100 * (df1i['close'] - lo_lo) / (hi_hi - lo_lo).replace(0, np.nan)
df1i['stoch_k'] = raw_k.rolling(3).mean()
df1i['stoch_d'] = df1i['stoch_k'].rolling(3).mean()

# BB direction indicators
bb_w = df1i['bb_upper'] - df1i['bb_lower']
df1i['bb_width'] = bb_w
df1i['bb_width_prev'] = bb_w.shift(1)
df1i['bb_width_d3'] = bb_w - bb_w.shift(3)       # width change over 3 bars
df1i['bb_width_d5'] = bb_w - bb_w.shift(5)       # width change over 5 bars
df1i['bb_mid_d3'] = df1i['bb_middle'] - df1i['bb_middle'].shift(3)  # middle direction 3 bars
df1i['bb_mid_d5'] = df1i['bb_middle'] - df1i['bb_middle'].shift(5)  # middle direction 5 bars

print("Computing 15m trends...")
tc = {}
for i in range(21, len(df15i)):
    w = df15i.iloc[:i + 1]
    tc[df15i.iloc[i]['time']] = detect_trend(w, 0.15, min_adx=20)
t15 = np.array(sorted(tc.keys()))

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
            min_confluence=min_conf, willr_low=-85, willr_high=-15,
            use_stoch_filter=True)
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

# ═══════════════════════════════════════════════════════════
# DEFINE BB DIRECTION FILTERS
# ═══════════════════════════════════════════════════════════

filters = {
    "BASELINE (Stoch ON)": None,

    # BB expanding (width tăng so với bar trước)
    "BB expanding (1bar)": lambda bar, side: (
        pd.isna(bar.get('bb_width_prev')) or bar['bb_width'] > bar['bb_width_prev']
    ),

    # BB expanding over 3 bars
    "BB expanding (3bar)": lambda bar, side: (
        pd.isna(bar.get('bb_width_d3')) or bar['bb_width_d3'] > 0
    ),

    # BB mid direction (3 bars): LONG = mid up, SHORT = mid down
    "BB mid direction (3bar)": lambda bar, side: (
        pd.isna(bar.get('bb_mid_d3')) or
        (side == 'LONG' and bar['bb_mid_d3'] > 0) or
        (side == 'SHORT' and bar['bb_mid_d3'] < 0)
    ),

    # BB mid direction (5 bars)
    "BB mid direction (5bar)": lambda bar, side: (
        pd.isna(bar.get('bb_mid_d5')) or
        (side == 'LONG' and bar['bb_mid_d5'] > 0) or
        (side == 'SHORT' and bar['bb_mid_d5'] < 0)
    ),

    # COMBO: BB expanding OR BB mid aligned (3bar)
    "BB expand OR mid dir (3b)": lambda bar, side: (
        pd.isna(bar.get('bb_width_d3')) or pd.isna(bar.get('bb_mid_d3')) or
        bar['bb_width_d3'] > 0 or
        (side == 'LONG' and bar['bb_mid_d3'] > 0) or
        (side == 'SHORT' and bar['bb_mid_d3'] < 0)
    ),

    # COMBO: BB expanding AND BB mid aligned (3bar)  
    "BB expand AND mid dir (3b)": lambda bar, side: (
        pd.isna(bar.get('bb_width_d3')) or pd.isna(bar.get('bb_mid_d3')) or
        (bar['bb_width_d3'] > 0 and (
            (side == 'LONG' and bar['bb_mid_d3'] > 0) or
            (side == 'SHORT' and bar['bb_mid_d3'] < 0)
        ))
    ),

    # BB expanding OR mid aligned (5bar)
    "BB expand OR mid dir (5b)": lambda bar, side: (
        pd.isna(bar.get('bb_width_d5')) or pd.isna(bar.get('bb_mid_d5')) or
        bar['bb_width_d5'] > 0 or
        (side == 'LONG' and bar['bb_mid_d5'] > 0) or
        (side == 'SHORT' and bar['bb_mid_d5'] < 0)
    ),

    # BB expanding AND mid aligned (5bar)
    "BB expand AND mid dir (5b)": lambda bar, side: (
        pd.isna(bar.get('bb_width_d5')) or pd.isna(bar.get('bb_mid_d5')) or
        (bar['bb_width_d5'] > 0 and (
            (side == 'LONG' and bar['bb_mid_d5'] > 0) or
            (side == 'SHORT' and bar['bb_mid_d5'] < 0)
        ))
    ),
}

# ═══════════════════════════════════════════════════════════
# RUN TESTS — chỉ C=4 (optimal)
# ═══════════════════════════════════════════════════════════
CONF = 4
print(f"\n{'='*100}")
print(f"  TEST BB DIRECTION FILTER — C={CONF} — with Stoch K/D ON")
print(f"  Base: WillR=ON[-85,-15], RSI5=ON(57/45), ATR=ON(0.10%), Stoch=ON")
print(f"{'='*100}\n")

results = []
total = len(filters)
for i, (fname, ffn) in enumerate(filters.items(), 1):
    r = run_test(fname, CONF, ffn)
    results.append(r)
    wr_s = f"{r['wr']:.1f}%" if r['trades'] > 0 else "N/A"
    pnl_s = f"{r['pnl']:+.2f}%" if r['trades'] > 0 else "N/A"
    print(f"  [{i:2d}/{total}] {fname:30s} T={r['trades']:3d} WR={wr_s:>6s} PnL={pnl_s:>8s} PF={r['pf']:.2f} DD={r['dd']:.2f}% blk={r['blocked']}")

# ═══════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════
base = results[0]
print(f"\n{'='*100}")
print(f"  SO SÁNH VỚI BASELINE (C={CONF}, Stoch ON)")
print(f"  Baseline: T={base['trades']} WR={base['wr']:.1f}% PnL={base['pnl']:+.2f}% PF={base['pf']:.2f} DD={base['dd']:.2f}%")
print(f"{'='*100}")
print(f"  {'Filter':30s} {'Trades':>6s} {'WR%':>6s} {'dWR':>6s} {'PnL%':>8s} {'dPnL':>7s} {'PF':>5s} {'DD%':>6s} {'Blk':>4s} {'Verdict':>10s}")
print(f"  {'-'*30} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*7} {'-'*5} {'-'*6} {'-'*4} {'-'*10}")

for r in results:
    dwr = r['wr'] - base['wr']
    dpnl = r['pnl'] - base['pnl']
    better = dwr > 0 and dpnl > 0
    verdict = "BETTER" if better else ("SAME" if r['label'] == base['label'] else "WORSE")
    if r['trades'] < 15:
        verdict = "LOW_N"
    print(f"  {r['label']:30s} {r['trades']:6d} {r['wr']:5.1f}% {dwr:+5.1f}% {r['pnl']:+7.2f}% {dpnl:+6.2f}% {r['pf']:5.2f} {r['dd']:5.2f}% {r['blocked']:4d} {verdict:>10s}")

print(f"\n  Done!")
