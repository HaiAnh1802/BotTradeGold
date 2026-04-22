"""
Tối ưu WR sâu — CHỈ chỉ báo kỹ thuật (không đổi session hours)
Sweep cả params HARDCODED trong strategy.py (WillR range, BB position, pullback...)
"""
import json, time, os, sys
import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators
from strategy import detect_trend

with open("config.json", encoding="utf-8") as f:
    CFG = json.load(f)

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_data")

def load_data():
    df_1m = pd.read_csv(os.path.join(CACHE_DIR, "XAUT_USDT_1m.csv"))
    df_15m = pd.read_csv(os.path.join(CACHE_DIR, "XAUT_USDT_15m.csv"))
    for df in [df_1m, df_15m]:
        for c in ['open','high','low','close','volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df['time'] = pd.to_numeric(df['time'], errors='coerce')
        df['_dow'] = pd.to_datetime(df['time'], unit='s').dt.dayofweek
    df_1m = df_1m[df_1m['_dow']<5].drop(columns=['_dow']).reset_index(drop=True)
    df_15m = df_15m[df_15m['_dow']<5].drop(columns=['_dow']).reset_index(drop=True)
    return df_1m, df_15m


# ═══════════════════════════════════════════════════════════════
#  DETECT ENTRY — parameterized (mở hết hardcoded)
# ═══════════════════════════════════════════════════════════════

@dataclass
class Signal:
    side: str; entry_price: float; stop_loss: float; take_profit: float; reason: str = ""; score: int = 0

def detect_entry_v2(df, trend, **kw):
    """detect_entry với TẤT CẢ tham số mở — kể cả hardcoded."""
    tp_f = kw.get('tp_factor', 1.0)
    sl_f = kw.get('sl_factor', 0.5)
    min_rr = kw.get('min_rr', 1.5)
    min_ema_spread_entry = kw.get('min_ema_spread_entry', 0)
    min_bb_width = kw.get('min_bb_width', 0)
    use_macd = kw.get('use_macd_filter', False)
    use_willr = kw.get('use_willr_filter', True)
    use_atr = kw.get('use_atr_filter', True)
    use_rsi5 = kw.get('use_rsi5_filter', True)
    ema_align = kw.get('require_entry_ema_align', False)
    rsi5_l = kw.get('rsi5_long_min', 57)
    rsi5_s = kw.get('rsi5_short_max', 45)
    min_atr = kw.get('min_atr_pct', 0.10)
    min_conf = kw.get('min_confluence', 4)
    
    # ─── PARAMETERIZED HARDCODES ──────────────────────────────
    willr_low = kw.get('willr_low', -80)        # Williams %R lower bound
    willr_high = kw.get('willr_high', -20)       # Williams %R upper bound
    willr_directional = kw.get('willr_directional', False)  # LONG: willr > midpoint, SHORT: willr < midpoint
    bb_pos_long_max = kw.get('bb_pos_long_max', 0.6)   # Max BB position for LONG
    bb_pos_short_min = kw.get('bb_pos_short_min', 0.4)  # Min BB position for SHORT
    pullback_thresh = kw.get('pullback_thresh', 0.15)    # BB proximity for pullback
    mom_min_count = kw.get('mom_min_count', 2)           # Min momentum candles
    use_rsi14_filter = kw.get('use_rsi14_filter', False) # Hard filter RSI14
    rsi14_ob = kw.get('rsi14_ob', 70)                    # RSI14 overbought
    rsi14_os = kw.get('rsi14_os', 30)                    # RSI14 oversold
    use_adx_entry = kw.get('use_adx_entry', False)       # ADX on entry TF
    adx_entry_min = kw.get('adx_entry_min', 20)
    
    if df is None or len(df) < 3 or trend == "NEUTRAL":
        return None
    last = df.iloc[-1]; prev = df.iloc[-2]
    needed = ['ema_fast','ema_mid','ema_slow','bb_upper','bb_lower','bb_middle','bb_width']
    if any(pd.isna(last[c]) for c in needed):
        return None
    close = last['close']; bb_upper = last['bb_upper']; bb_lower = last['bb_lower']
    bb_width = last['bb_width']; bb_range = bb_upper - bb_lower
    if bb_range <= 0: return None
    if min_bb_width > 0 and bb_width < min_bb_width: return None
    if min_ema_spread_entry > 0:
        if abs(last['ema_fast'] - last['ema_slow']) / bb_range < min_ema_spread_entry: return None
    bb_position = (close - bb_lower) / bb_range
    
    # ─── RSI14 Hard Filter ────────────────────────────────────
    if use_rsi14_filter:
        rsi14 = last.get('rsi', float('nan'))
        if pd.notna(rsi14):
            if trend == "BULLISH" and rsi14 > rsi14_ob: return None   # Quá mua → không LONG
            if trend == "BEARISH" and rsi14 < rsi14_os: return None   # Quá bán → không SHORT
    
    # ─── ADX Entry TF Filter ─────────────────────────────────
    if use_adx_entry:
        adx_e = last.get('adx', float('nan'))
        if pd.notna(adx_e) and adx_e < adx_entry_min: return None
    
    # ─── Filter functions ─────────────────────────────────────
    def _macd(side):
        if not use_macd: return False
        if 'macd_hist' not in last.index or pd.isna(last['macd_hist']): return False
        if pd.isna(prev.get('macd_hist', float('nan'))): return False
        h, ph = last['macd_hist'], prev['macd_hist']
        mv, ms = last.get('macd', float('nan')), last.get('macd_signal', float('nan'))
        has = pd.notna(mv) and pd.notna(ms)
        if side == "LONG": return (h > ph) or (has and mv > ms)
        else: return (h < ph) or (has and mv < ms)
    
    def _willr(side):
        if not use_willr: return False
        w = last.get('willr', float('nan'))
        if pd.isna(w): return False
        if willr_directional:
            mid = (willr_low + willr_high) / 2
            if side == "LONG": return willr_low < w < willr_high and w > mid
            else: return willr_low < w < willr_high and w < mid
        return willr_low < w < willr_high
    
    def _atr():
        if not use_atr: return False
        a = last.get('atr_pct', float('nan'))
        return pd.notna(a) and a > min_atr
    
    def _rsi5(side):
        if not use_rsi5: return False
        r = last.get('rsi5', float('nan'))
        if pd.isna(r): return False
        return r > rsi5_l if side == "LONG" else r < rsi5_s
    
    def _ema_align(side):
        if not ema_align: return False
        ef, em, es = last['ema_fast'], last['ema_mid'], last['ema_slow']
        return (ef > em > es) if side == "LONG" else (ef < em < es)
    
    def _momentum(side):
        if len(df) < 4: return False
        cnt = 0
        for k in range(-3, 0):
            if abs(k) >= len(df): continue
            b = df.iloc[k]
            if side == "LONG" and b['close'] > b['open']: cnt += 1
            elif side == "SHORT" and b['close'] < b['open']: cnt += 1
        return cnt >= mom_min_count
    
    def _score(side):
        s = 1; c = []
        if _macd(side): s += 1; c.append("MACD")
        if _rsi5(side): s += 1; c.append("RSI5")
        if _willr(side): s += 1; c.append("WillR")
        if _atr(): s += 1; c.append("ATR")
        if _ema_align(side): s += 1; c.append("EMA")
        if _momentum(side): s += 1; c.append("Mom")
        return s, c
    
    # ─── LONG ────────────────────────────────────────────────
    if trend == "BULLISH":
        recent_pullback = False
        for i in range(-4, -1):
            if abs(i) > len(df): continue
            c2 = df.iloc[i]
            if pd.notna(c2['bb_lower']) and pd.notna(c2['bb_upper']):
                r = c2['bb_upper'] - c2['bb_lower']
                if r > 0 and (c2['low'] - c2['bb_lower']) / r < pullback_thresh:
                    recent_pullback = True; break
        crossed = prev['close'] <= prev['ema_fast'] and close > last['ema_fast']
        xover = prev['ema_fast'] <= prev['ema_mid'] and last['ema_fast'] > last['ema_mid']
        near_slow = bb_range > 0 and abs(last['low'] - last['ema_slow']) / bb_range < pullback_thresh
        bounce = near_slow and close > last['ema_slow']
        trigger = (recent_pullback and crossed) or xover or (bounce and close > last['ema_fast'])
        
        if trigger and close > last['ema_fast'] and bb_position < bb_pos_long_max:
            score, conf = _score("LONG")
            if score < min_conf: return None
            sl = close - bb_width * sl_f; tp = close + bb_width * tp_f
            risk = close - sl; reward = tp - close
            if risk > 0 and reward / risk >= min_rr:
                return Signal("LONG", close, round(sl, 4), round(tp, 4), score=score)
    
    # ─── SHORT ───────────────────────────────────────────────
    elif trend == "BEARISH":
        recent_rally = False
        for i in range(-4, -1):
            if abs(i) > len(df): continue
            c2 = df.iloc[i]
            if pd.notna(c2['bb_upper']) and pd.notna(c2['bb_lower']):
                r = c2['bb_upper'] - c2['bb_lower']
                if r > 0 and (c2['bb_upper'] - c2['high']) / r < pullback_thresh:
                    recent_rally = True; break
        crossed = prev['close'] >= prev['ema_fast'] and close < last['ema_fast']
        xover = prev['ema_fast'] >= prev['ema_mid'] and last['ema_fast'] < last['ema_mid']
        near_slow = bb_range > 0 and abs(last['high'] - last['ema_slow']) / bb_range < pullback_thresh
        reject = near_slow and close < last['ema_slow']
        trigger = (recent_rally and crossed) or xover or (reject and close < last['ema_fast'])
        
        if trigger and close < last['ema_fast'] and bb_position > bb_pos_short_min:
            score, conf = _score("SHORT")
            if score < min_conf: return None
            sl = close + bb_width * sl_f; tp = close - bb_width * tp_f
            risk = sl - close; reward = close - tp
            if risk > 0 and reward / risk >= min_rr:
                return Signal("SHORT", close, round(sl, 4), round(tp, 4), score=score)
    
    return None


# ═══════════════════════════════════════════════════════════════
#  FAST BACKTEST
# ═══════════════════════════════════════════════════════════════

def fast_backtest(df_1m_ind, trend_cache, times_15m, **kw):
    cd_bars = kw.get('cooldown_bars', 60)
    skip_h = kw.get('skip_hours', [3, 4, 7])
    trades = []; in_pos = False; cd_until = 0; pos = None; half = False; lb = 35

    def get_trend(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        return trend_cache[times_15m[idx]] if idx >= 0 else "NEUTRAL"

    for i in range(lb, len(df_1m_ind)):
        bar = df_1m_ind.iloc[i]; ts = bar['time']
        if in_pos and pos:
            h = bar['high']; l = bar['low']; e = pos['entry']
            tp_f = kw.get('tp_factor', 1.0); sl_f = kw.get('sl_factor', 0.5)
            if pos['side'] == 'LONG':
                htp = e + (pos['tp'] - e) * 0.5
                if l <= pos['sl']:
                    pnl = pos.get('pnl_half', 0) if half else ((pos['sl'] - e) / e) * 100
                    trades.append({'pnl': pnl}); in_pos = False; half = False; cd_until = i + cd_bars; pos = None; continue
                if not half and h >= htp:
                    pos['pnl_half'] = ((htp - e) / e) * 100 * 0.5; pos['sl'] = e; half = True
                if h >= pos['tp']:
                    pnl = pos['pnl_half'] + ((pos['tp'] - e) / e) * 100 * 0.5 if half else ((pos['tp'] - e) / e) * 100
                    trades.append({'pnl': pnl}); in_pos = False; half = False; cd_until = i + cd_bars; pos = None; continue
            else:
                htp = e - (e - pos['tp']) * 0.5
                if h >= pos['sl']:
                    pnl = pos.get('pnl_half', 0) if half else ((e - pos['sl']) / e) * 100
                    trades.append({'pnl': pnl}); in_pos = False; half = False; cd_until = i + cd_bars; pos = None; continue
                if not half and l <= htp:
                    pos['pnl_half'] = ((e - htp) / e) * 100 * 0.5; pos['sl'] = e; half = True
                if l <= pos['tp']:
                    pnl = pos['pnl_half'] + ((e - pos['tp']) / e) * 100 * 0.5 if half else ((e - pos['tp']) / e) * 100
                    trades.append({'pnl': pnl}); in_pos = False; half = False; cd_until = i + cd_bars; pos = None; continue
        if in_pos or i < cd_until: continue
        trend = get_trend(ts)
        if skip_h:
            if datetime.fromtimestamp(ts).hour in skip_h: continue
        w = df_1m_ind.iloc[max(0, i - lb):i + 1].copy().reset_index(drop=True)
        sig = detect_entry_v2(w, trend, **kw)
        if sig:
            pos = {'side': sig.side, 'entry': sig.entry_price, 'tp': sig.take_profit, 'sl': sig.stop_loss}
            in_pos = True
    return trades

def stats(trades):
    if not trades: return {'n': 0, 'wr': 0, 'pnl': 0, 'pf': 0, 'dd': 0}
    n = len(trades); w = sum(1 for t in trades if t['pnl'] > 0)
    pnl = sum(t['pnl'] for t in trades)
    gp = sum(t['pnl'] for t in trades if t['pnl'] > 0)
    gl = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
    eq = pk = dd = 0
    for t in trades: eq += t['pnl']; pk = max(pk, eq); dd = max(dd, pk - eq)
    return {'n': n, 'wr': w / n * 100, 'pnl': pnl, 'pf': gp / gl if gl > 0 else 99, 'dd': dd}

def pr(label, s, base_wr):
    m = " ⭐" if s['wr'] > base_wr and s['n'] >= 40 else ""
    print(f"  {label:55s}│ {s['n']:3d} │ WR={s['wr']:5.1f}% │ PnL={s['pnl']:+7.2f}% │ PF={s['pf']:.2f} │ DD={s['dd']:.2f}%{m}")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df_1m, df_15m = load_data()
    print("⏳ Tính indicators...")
    ef, em, es = 5, 10, 20
    df_1m_ind = add_indicators(df_1m, ef, em, es, 20, 2.0)
    df_15m_ind = add_indicators(df_15m, ef, em, es, 20, 2.0)

    def build_trend(adx=20, spread=0.15):
        tc = {}
        for i in range(21, len(df_15m_ind)):
            w = df_15m_ind.iloc[:i + 1]
            tc[df_15m_ind.iloc[i]['time']] = detect_trend(w, spread, min_adx=adx)
        return tc, np.array(sorted(tc.keys()))

    tc20, t15 = build_trend(20)
    print("✅ Sẵn sàng\n")

    BASE = {
        'tp_factor': 1.0, 'sl_factor': 0.5, 'min_rr': 1.5, 'cooldown_bars': 60,
        'use_macd_filter': False, 'use_willr_filter': True, 'use_atr_filter': True,
        'use_rsi5_filter': True, 'rsi5_long_min': 57, 'rsi5_short_max': 45,
        'min_atr_pct': 0.10, 'require_entry_ema_align': False, 'min_confluence': 4,
        'skip_hours': [3, 4, 7], 'min_ema_spread_entry': 0, 'min_bb_width': 0,
        # Hardcoded defaults
        'willr_low': -80, 'willr_high': -20, 'willr_directional': False,
        'bb_pos_long_max': 0.6, 'bb_pos_short_min': 0.4,
        'pullback_thresh': 0.15, 'mom_min_count': 2,
        'use_rsi14_filter': False, 'rsi14_ob': 70, 'rsi14_os': 30,
        'use_adx_entry': False, 'adx_entry_min': 20,
    }

    t0 = time.time()
    bl = stats(fast_backtest(df_1m_ind, tc20, t15, **BASE))
    bw = bl['wr']
    print("=" * 110)
    print("  BASELINE (config hiện tại)")
    print("=" * 110)
    pr("CURRENT", bl, 999)

    # ═══ 1. WILLIAMS %R RANGES ═══
    print(f"\n{'='*110}\n  1. WILLIAMS %R — Vùng lọc & chiều\n{'='*110}")
    willr_tests = [
        (-80, -20, False, "Symmetric -80/-20 (current)"),
        (-75, -25, False, "Tighter -75/-25"),
        (-70, -30, False, "Tight -70/-30"),
        (-85, -15, False, "Wider -85/-15"),
        (-90, -10, False, "Very wide -90/-10"),
        (-80, -20, True,  "Directional -80/-20 (L>mid, S<mid)"),
        (-70, -30, True,  "Directional -70/-30"),
        (-75, -25, True,  "Directional -75/-25"),
        (-60, -40, False, "Very tight -60/-40"),
        (-80, -40, False, "Asymmetric -80/-40 (skip near oversold)"),
        (-60, -20, False, "Asymmetric -60/-20 (skip near overbought)"),
    ]
    for wl, wh, wd, label in willr_tests:
        c = {**BASE, 'willr_low': wl, 'willr_high': wh, 'willr_directional': wd}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"WillR [{wl},{wh}] dir={wd} — {label}", s, bw)

    # ═══ 2. BB POSITION THRESHOLDS ═══
    print(f"\n{'='*110}\n  2. BB POSITION — Ngưỡng vào lệnh\n{'='*110}")
    for lmax in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        for smin in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
            c = {**BASE, 'bb_pos_long_max': lmax, 'bb_pos_short_min': smin}
            s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
            if s['wr'] > bw and s['n'] >= 40:
                pr(f"BB pos LONG<{lmax} SHORT>{smin}", s, bw)

    # ═══ 3. PULLBACK PROXIMITY ═══
    print(f"\n{'='*110}\n  3. PULLBACK PROXIMITY — Ngưỡng gần BB\n{'='*110}")
    for pt in [0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]:
        c = {**BASE, 'pullback_thresh': pt}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"Pullback thresh = {pt}", s, bw)

    # ═══ 4. ATR THRESHOLD ═══
    print(f"\n{'='*110}\n  4. ATR THRESHOLD\n{'='*110}")
    for at in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]:
        c = {**BASE, 'min_atr_pct': at}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"ATR > {at:.2f}%", s, bw)

    # ═══ 5. RSI5 FINE-TUNE ═══
    print(f"\n{'='*110}\n  5. RSI5 THRESHOLDS\n{'='*110}")
    for rl in [55, 57, 60, 65]:
        for rs in [38, 43, 45]:
            c = {**BASE, 'rsi5_long_min': rl, 'rsi5_short_max': rs}
            s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
            pr(f"RSI5 L>{rl} S<{rs}", s, bw)

    # ═══ 6. RSI14 HARD FILTER (mới) ═══
    print(f"\n{'='*110}\n  6. RSI14 HARD FILTER (block overbought/oversold entry)\n{'='*110}")
    for ob in [65, 70, 75]:
        for os_val in [25, 30, 35]:
            c = {**BASE, 'use_rsi14_filter': True, 'rsi14_ob': ob, 'rsi14_os': os_val}
            s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
            pr(f"RSI14 block OB>{ob} OS<{os_val}", s, bw)

    # ═══ 7. MOMENTUM STRICTNESS ═══
    print(f"\n{'='*110}\n  7. MOMENTUM STRICTNESS\n{'='*110}")
    for mc in [1, 2, 3]:
        c = {**BASE, 'mom_min_count': mc}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"Momentum ≥ {mc}/3 candles", s, bw)

    # ═══ 8. MIN CONFLUENCE ═══
    print(f"\n{'='*110}\n  8. MIN CONFLUENCE\n{'='*110}")
    for conf in [3, 4, 5]:
        c = {**BASE, 'min_confluence': conf}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"Confluence ≥ {conf}", s, bw)

    # ═══ 9. MACD + CONFLUENCE ═══
    print(f"\n{'='*110}\n  9. MACD ON (thêm filter)\n{'='*110}")
    for macd_on in [True, False]:
        for conf in [3, 4, 5]:
            c = {**BASE, 'use_macd_filter': macd_on, 'min_confluence': conf}
            s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
            pr(f"MACD={'ON' if macd_on else 'OFF'} Conf≥{conf}", s, bw)

    # ═══ 10. BB WIDTH FILTER ═══
    print(f"\n{'='*110}\n  10. BB WIDTH FILTER\n{'='*110}")
    for bwf in [0, 3, 5, 7, 10, 12, 15]:
        c = {**BASE, 'min_bb_width': bwf}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"BB Width ≥ {bwf}", s, bw)

    # ═══ 11. ADX ON ENTRY TF ═══
    print(f"\n{'='*110}\n  11. ADX ON ENTRY TF (1m)\n{'='*110}")
    for adx_e in [10, 15, 20, 25, 30]:
        c = {**BASE, 'use_adx_entry': True, 'adx_entry_min': adx_e}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"ADX 1m ≥ {adx_e}", s, bw)

    # ═══ 12. ADX 15m THRESHOLD ═══
    print(f"\n{'='*110}\n  12. ADX 15m THRESHOLD\n{'='*110}")
    for adx_val in [15, 20, 25, 30, 35]:
        tc, t = build_trend(adx_val)
        s = stats(fast_backtest(df_1m_ind, tc, t, **BASE))
        pr(f"ADX 15m ≥ {adx_val}", s, bw)

    # ═══ 13. COOLDOWN ═══
    print(f"\n{'='*110}\n  13. COOLDOWN\n{'='*110}")
    for cd in [30, 45, 60, 90, 120, 180]:
        c = {**BASE, 'cooldown_bars': cd}
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **c))
        pr(f"Cooldown = {cd}m", s, bw)

    # ═══ 14. BEST COMBOS ═══
    print(f"\n{'='*110}\n  14. BEST COMBOS (kết hợp cải thiện tốt nhất)\n{'='*110}")
    combos = [
        ("WillR[-70,-30] + BBpos L<0.55", {**BASE, 'willr_low':-70, 'willr_high':-30, 'bb_pos_long_max':0.55}),
        ("WillR[-75,-25] + ATR>0.12", {**BASE, 'willr_low':-75, 'willr_high':-25, 'min_atr_pct':0.12}),
        ("WillR directional + ATR>0.12", {**BASE, 'willr_directional':True, 'min_atr_pct':0.12}),
        ("BBpos L<0.55 S>0.45 + ATR>0.12", {**BASE, 'bb_pos_long_max':0.55, 'bb_pos_short_min':0.45, 'min_atr_pct':0.12}),
        ("BBpos L<0.50 S>0.50", {**BASE, 'bb_pos_long_max':0.50, 'bb_pos_short_min':0.50}),
        ("Pullback 0.20 + BBpos L<0.55", {**BASE, 'pullback_thresh':0.20, 'bb_pos_long_max':0.55}),
        ("RSI5 L>60 S<43 + WillR[-70,-30]", {**BASE, 'rsi5_long_min':60, 'rsi5_short_max':43, 'willr_low':-70, 'willr_high':-30}),
        ("RSI14 OB70/OS30 + Conf≥4", {**BASE, 'use_rsi14_filter':True, 'rsi14_ob':70, 'rsi14_os':30}),
        ("RSI14 OB65/OS35 + ATR>0.12", {**BASE, 'use_rsi14_filter':True, 'rsi14_ob':65, 'rsi14_os':35, 'min_atr_pct':0.12}),
        ("MACD ON + Conf≥4", {**BASE, 'use_macd_filter':True}),
        ("MACD ON + Conf≥5", {**BASE, 'use_macd_filter':True, 'min_confluence':5}),
        ("BBW≥7 + ATR>0.12", {**BASE, 'min_bb_width':7, 'min_atr_pct':0.12}),
        ("Cooldown=90 + WillR[-70,-30]", {**BASE, 'cooldown_bars':90, 'willr_low':-70, 'willr_high':-30}),
        ("WillR dir + RSI5 60/43 + ATR>0.12", {**BASE, 'willr_directional':True, 'rsi5_long_min':60, 'rsi5_short_max':43, 'min_atr_pct':0.12}),
        ("FULL: WillR[-70,-30] BBpos55/45 ATR>0.12 RSI5 60/43", {**BASE, 'willr_low':-70, 'willr_high':-30, 'bb_pos_long_max':0.55, 'bb_pos_short_min':0.45, 'min_atr_pct':0.12, 'rsi5_long_min':60, 'rsi5_short_max':43}),
        ("FULL: WillR dir BBpos55/45 ATR>0.15", {**BASE, 'willr_directional':True, 'bb_pos_long_max':0.55, 'bb_pos_short_min':0.45, 'min_atr_pct':0.15}),
        ("FULL: RSI14 + WillR[-70,-30] + BBpos55/45", {**BASE, 'use_rsi14_filter':True, 'willr_low':-70, 'willr_high':-30, 'bb_pos_long_max':0.55, 'bb_pos_short_min':0.45}),
        ("EMA Align ON + Conf≥4", {**BASE, 'require_entry_ema_align':True}),
        ("EMA Align ON + MACD ON + Conf≥4", {**BASE, 'require_entry_ema_align':True, 'use_macd_filter':True}),
        ("Pullback 0.20 + WillR[-75,-25] dir + ATR>0.12", {**BASE, 'pullback_thresh':0.20, 'willr_low':-75, 'willr_high':-25, 'willr_directional':True, 'min_atr_pct':0.12}),
    ]
    
    all_results = [("BASELINE", bl, BASE)]
    for label, cfg in combos:
        s = stats(fast_backtest(df_1m_ind, tc20, t15, **cfg))
        pr(label, s, bw)
        all_results.append((label, s, cfg))
    
    # ═══ RANKING ═══
    print(f"\n{'='*110}")
    print("  🏆 TOP 15 BY WIN RATE (≥40 trades)")
    print("=" * 110)
    valid = [(l, s, c) for l, s, c in all_results if s['n'] >= 40]
    by_wr = sorted(valid, key=lambda x: (x[1]['wr'], x[1]['pnl']), reverse=True)
    for i, (label, s, cfg) in enumerate(by_wr[:15]):
        pr(f"#{i+1} {label}", s, bw)

    print(f"\n  🏆 TOP 10 BY PnL (≥40 trades)")
    print("  " + "-" * 108)
    by_pnl = sorted(valid, key=lambda x: (x[1]['pnl'], x[1]['wr']), reverse=True)
    for i, (label, s, cfg) in enumerate(by_pnl[:10]):
        pr(f"#{i+1} {label}", s, bw)

    elapsed = time.time() - t0
    print(f"\n{'='*110}")
    print(f"  ✅ HOÀN TẤT — {elapsed:.0f}s")
    print(f"  BASELINE: {bl['n']} trades │ WR={bl['wr']:.1f}% │ PnL={bl['pnl']:+.2f}% │ PF={bl['pf']:.2f}")
    
    if by_wr and by_wr[0][1]['wr'] > bw:
        best_l, best_s, best_c = by_wr[0]
        print(f"  BEST WR:  {best_s['n']} trades │ WR={best_s['wr']:.1f}% │ PnL={best_s['pnl']:+.2f}% │ PF={best_s['pf']:.2f}")
        print(f"  Config:   {best_l}")
        changes = []
        for k, v in best_c.items():
            if k in BASE and BASE[k] != v:
                changes.append(f"{k}: {BASE[k]} → {v}")
        if changes:
            print(f"  Changes:  {', '.join(changes)}")
    print(f"{'='*110}")
