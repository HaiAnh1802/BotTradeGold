"""Quick test: Vol > 1.2x MA at C=3,4,5 (the 3 missing tests)"""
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

# Volume ratio
df1i['vol_ratio'] = df1i['volume'] / df1i['vol_ma']

# 15m trends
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

vol_filter = lambda bar, side: (pd.isna(bar.get('vol_ratio')) or bar.get('vol_ratio', 1) > 1.2)

print("\nRunning Vol > 1.2x MA tests...")
for conf in [3, 4, 5]:
    r = run_test(f"Vol > 1.2x MA", conf, vol_filter)
    wr_s = f"{r['wr']:.1f}%" if r['trades'] > 0 else "N/A"
    pnl_s = f"{r['pnl']:+.2f}%" if r['trades'] > 0 else "N/A"
    print(f"  C={conf} Vol > 1.2x MA  T={r['trades']:3d} WR={wr_s:>6s} PnL={pnl_s:>8s} PF={r['pf']:.2f} DD={r['dd']:.2f}% blk={r['blocked']}")

print("\nDone!")
