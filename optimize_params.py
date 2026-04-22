"""
Tối ưu toàn diện các tham số hiện tại của bot.
Test từng nhóm tham số để tìm cấu hình tốt nhất.
"""
import json, time, sys, os
import numpy as np
import pandas as pd
from datetime import datetime
from itertools import combinations

# Import từ bot
from indicators import add_indicators
from strategy import detect_trend, detect_entry

# ─── Load config & data ──────────────────────────────────────
with open("config.json", encoding="utf-8") as f:
    CFG = json.load(f)

PROXY = CFG.get("proxy")
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_data")

def load_data():
    """Load dữ liệu 1m và 15m từ cache."""
    path_1m = os.path.join(CACHE_DIR, "XAUT_USDT_1m.csv")
    path_15m = os.path.join(CACHE_DIR, "XAUT_USDT_15m.csv")
    
    df_1m = pd.read_csv(path_1m)
    df_15m = pd.read_csv(path_15m)
    print(f"📦 Cache: {len(df_1m)} nến 1m, {len(df_15m)} nến 15m")
    
    for df in [df_1m, df_15m]:
        for c in ['open', 'high', 'low', 'close', 'volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df['time'] = pd.to_numeric(df['time'], errors='coerce')
        df['_dt'] = pd.to_datetime(df['time'], unit='s')
        df['_dow'] = df['_dt'].dt.dayofweek
    
    df_1m = df_1m[df_1m['_dow'] < 5].drop(columns=['_dt','_dow']).reset_index(drop=True)
    df_15m = df_15m[df_15m['_dow'] < 5].drop(columns=['_dt','_dow']).reset_index(drop=True)
    
    print(f"📅 Sau lọc T7/CN: {len(df_1m)} nến 1m, {len(df_15m)} nến 15m\n")
    return df_1m, df_15m


def fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **kwargs):
    """Backtest nhanh — dùng indicators đã tính sẵn."""
    tp_factor = kwargs.get('tp_factor', 1.0)
    sl_factor = kwargs.get('sl_factor', 0.5)
    min_rr = kwargs.get('min_rr', 1.5)
    min_ema_spread = kwargs.get('min_ema_spread', 0.15)
    min_ema_spread_entry = kwargs.get('min_ema_spread_entry', 0.0)
    min_bb_width = kwargs.get('min_bb_width', 0)
    cooldown_bars = kwargs.get('cooldown_bars', 60)
    use_macd_filter = kwargs.get('use_macd_filter', False)
    use_willr_filter = kwargs.get('use_willr_filter', True)
    use_atr_filter = kwargs.get('use_atr_filter', True)
    use_rsi5_filter = kwargs.get('use_rsi5_filter', True)
    rsi5_long_min = kwargs.get('rsi5_long_min', 55)
    rsi5_short_max = kwargs.get('rsi5_short_max', 45)
    min_atr_pct = kwargs.get('min_atr_pct', 0.03)
    require_entry_ema_align = kwargs.get('require_entry_ema_align', False)
    min_confluence = kwargs.get('min_confluence', 3)
    use_session_filter = kwargs.get('use_session_filter', True)
    skip_hours = kwargs.get('skip_hours', [3, 4, 7])
    
    trades = []
    in_position = False
    cooldown_until = 0
    position = None
    half_closed = False
    lookback = 35
    
    def get_trend_at(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        if idx < 0:
            return "NEUTRAL"
        return trend_cache[times_15m[idx]]
    
    for i in range(lookback, len(df_1m_ind)):
        bar = df_1m_ind.iloc[i]
        ts = bar['time']
        
        # Position management
        if in_position and position:
            high = bar['high']
            low = bar['low']
            entry = position['entry']
            
            if position['side'] == 'LONG':
                half_tp = entry + (position['tp'] - entry) * 0.5
                if low <= position['sl']:
                    if half_closed:
                        pnl = position.get('pnl_half', 0)
                        result = 'HALF_TP'
                    else:
                        pnl = ((position['sl'] - entry) / entry) * 100
                        result = 'SL'
                    trades.append({'side': 'LONG', 'pnl': pnl, 'result': result})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
                if not half_closed and high >= half_tp:
                    position['pnl_half'] = ((half_tp - entry) / entry) * 100 * 0.5
                    position['sl'] = entry
                    half_closed = True
                if high >= position['tp']:
                    if half_closed:
                        pnl = position['pnl_half'] + ((position['tp'] - entry) / entry) * 100 * 0.5
                    else:
                        pnl = ((position['tp'] - entry) / entry) * 100
                    trades.append({'side': 'LONG', 'pnl': pnl, 'result': 'TP'})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
            else:
                half_tp = entry - (entry - position['tp']) * 0.5
                if high >= position['sl']:
                    if half_closed:
                        pnl = position.get('pnl_half', 0)
                        result = 'HALF_TP'
                    else:
                        pnl = ((entry - position['sl']) / entry) * 100
                        result = 'SL'
                    trades.append({'side': 'SHORT', 'pnl': pnl, 'result': result})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
                if not half_closed and low <= half_tp:
                    position['pnl_half'] = ((entry - half_tp) / entry) * 100 * 0.5
                    position['sl'] = entry
                    half_closed = True
                if low <= position['tp']:
                    if half_closed:
                        pnl = position['pnl_half'] + ((entry - position['tp']) / entry) * 100 * 0.5
                    else:
                        pnl = ((entry - position['tp']) / entry) * 100
                    trades.append({'side': 'SHORT', 'pnl': pnl, 'result': 'TP'})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
        
        if in_position or i < cooldown_until:
            continue
        
        trend = get_trend_at(ts)
        
        if use_session_filter and skip_hours:
            bar_hour = datetime.fromtimestamp(ts).hour
            if bar_hour in skip_hours:
                continue
        
        window = df_1m_ind.iloc[max(0, i - lookback):i + 1].copy().reset_index(drop=True)
        signal = detect_entry(window, trend, tp_factor, sl_factor, min_rr,
                              min_ema_spread_entry=min_ema_spread_entry,
                              min_bb_width=min_bb_width,
                              use_macd_filter=use_macd_filter,
                              use_willr_filter=use_willr_filter,
                              use_atr_filter=use_atr_filter,
                              use_rsi5_filter=use_rsi5_filter,
                              rsi5_long_min=rsi5_long_min,
                              rsi5_short_max=rsi5_short_max,
                              min_atr_pct=min_atr_pct,
                              require_entry_ema_align=require_entry_ema_align,
                              min_confluence=min_confluence)
        
        if signal:
            position = {'side': signal.side, 'entry': signal.entry_price,
                        'tp': signal.take_profit, 'sl': signal.stop_loss}
            in_position = True
    
    return trades


def calc_stats(trades):
    """Tính WR, PnL, PF từ danh sách trades."""
    if not trades:
        return {'n': 0, 'wr': 0, 'pnl': 0, 'pf': 0, 'max_dd': 0}
    
    n = len(trades)
    wins = sum(1 for t in trades if t['pnl'] > 0)
    wr = wins / n * 100
    pnl = sum(t['pnl'] for t in trades)
    
    gross_profit = sum(t['pnl'] for t in trades if t['pnl'] > 0)
    gross_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else 99
    
    # Max drawdown
    equity = 0
    peak = 0
    max_dd = 0
    for t in trades:
        equity += t['pnl']
        peak = max(peak, equity)
        dd = peak - equity
        max_dd = max(max_dd, dd)
    
    return {'n': n, 'wr': wr, 'pnl': pnl, 'pf': pf, 'max_dd': max_dd}


def print_result(label, stats, highlight=False):
    marker = " ⭐" if highlight else ""
    print(f"  {label:45s} │ {stats['n']:4d} trades │ WR={stats['wr']:5.1f}% │ PnL={stats['pnl']:+7.2f}% │ PF={stats['pf']:.2f} │ DD={stats['max_dd']:.2f}%{marker}")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df_1m, df_15m = load_data()
    
    # Pre-compute indicators once
    print("⏳ Tính indicators...")
    ema_f, ema_m, ema_s = CFG.get("ema_fast",5), CFG.get("ema_mid",10), CFG.get("ema_slow",20)
    bb_p, bb_s = CFG.get("bb_period",20), CFG.get("bb_std",2.0)
    
    df_1m_ind = add_indicators(df_1m, ema_f, ema_m, ema_s, bb_p, bb_s)
    df_15m_ind = add_indicators(df_15m, ema_f, ema_m, ema_s, bb_p, bb_s)
    
    # Pre-compute trend cache
    min_ema_spread = CFG.get("min_ema_spread", 0.15)
    min_adx = CFG.get("min_adx", 20)
    trend_cache = {}
    for i in range(21, len(df_15m_ind)):
        window = df_15m_ind.iloc[:i + 1]
        trend = detect_trend(window, min_ema_spread, min_adx=min_adx)
        trend_cache[df_15m_ind.iloc[i]['time']] = trend
    times_15m = np.array(sorted(trend_cache.keys()))
    
    print("✅ Sẵn sàng\n")
    
    # Base config
    BASE = {
        'tp_factor': 1.0, 'sl_factor': 0.5, 'min_rr': 1.5,
        'min_ema_spread': 0.15, 'min_ema_spread_entry': 0,
        'cooldown_bars': 60, 'min_adx': 20,
        'use_macd_filter': False,
        'use_willr_filter': True, 'use_atr_filter': True,
        'use_rsi5_filter': True,
        'rsi5_long_min': 55, 'rsi5_short_max': 45,
        'min_atr_pct': 0.03,
        'require_entry_ema_align': False,
        'min_confluence': 3,
        'use_session_filter': True, 'skip_hours': [3, 4, 7],
    }
    
    t0 = time.time()
    
    # ─── BASELINE ─────────────────────────────────────────────
    print("="*100)
    print("  PHASE 0: BASELINE (cấu hình hiện tại)")
    print("="*100)
    trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **BASE)
    baseline = calc_stats(trades)
    print_result("CURRENT CONFIG", baseline, True)
    
    results = []  # Collect all results for final ranking
    results.append(("CURRENT", baseline, BASE.copy()))
    
    # ─── PHASE 1: RSI5 Thresholds ────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 1: RSI5 Thresholds (tìm ngưỡng tối ưu)")
    print("="*100)
    
    for rsi_l in [50, 52, 55, 57, 60]:
        for rsi_s in [50, 48, 45, 43, 40]:
            cfg = {**BASE, 'rsi5_long_min': rsi_l, 'rsi5_short_max': rsi_s}
            trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
            s = calc_stats(trades)
            label = f"RSI5 LONG>{rsi_l} SHORT<{rsi_s}"
            is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
            print_result(label, s, is_best)
            results.append((label, s, cfg))
    
    # ─── PHASE 2: Williams %R Ranges ─────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 2: Williams %R Ranges (vùng lọc tối ưu)")
    print("="*100)
    
    # Test different WillR ranges by modifying the strategy behavior
    # Since WillR filter is hardcoded -80 to -20, we test ON/OFF + with other filters
    for willr_on in [True, False]:
        for atr_on in [True, False]:
            cfg = {**BASE, 'use_willr_filter': willr_on, 'use_atr_filter': atr_on}
            trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
            s = calc_stats(trades)
            label = f"WillR={'ON' if willr_on else 'OFF'} + ATR={'ON' if atr_on else 'OFF'}"
            is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
            print_result(label, s, is_best)
            results.append((label, s, cfg))
    
    # ─── PHASE 3: ATR Threshold Sweep ────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 3: ATR Threshold (ngưỡng volatility)")
    print("="*100)
    
    for atr_th in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]:
        cfg = {**BASE, 'min_atr_pct': atr_th}
        trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
        s = calc_stats(trades)
        label = f"ATR threshold > {atr_th:.2f}%"
        is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
        print_result(label, s, is_best)
        results.append((label, s, cfg))
    
    # ─── PHASE 4: Min Confluence ──────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 4: Min Confluence (số bộ lọc tối thiểu)")
    print("="*100)
    
    for mc in [2, 3, 4, 5]:
        cfg = {**BASE, 'min_confluence': mc}
        trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
        s = calc_stats(trades)
        label = f"Min Confluence = {mc}"
        is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
        print_result(label, s, is_best)
        results.append((label, s, cfg))
    
    # ─── PHASE 5: TP/SL Ratios ───────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 5: TP/SL Factors (quản lý vốn)")
    print("="*100)
    
    for tp in [0.8, 1.0, 1.2, 1.5, 2.0]:
        for sl in [0.3, 0.4, 0.5, 0.6, 0.7]:
            cfg = {**BASE, 'tp_factor': tp, 'sl_factor': sl}
            trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
            s = calc_stats(trades)
            label = f"TP={tp} SL={sl} (RR={tp/sl:.1f})"
            is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
            print_result(label, s, is_best)
            results.append((label, s, cfg))
    
    # ─── PHASE 6: MACD Filter ────────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 6: MACD Filter (bật/tắt + combo)")
    print("="*100)
    
    for macd_on in [True, False]:
        for mc in [2, 3, 4]:
            cfg = {**BASE, 'use_macd_filter': macd_on, 'min_confluence': mc}
            trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
            s = calc_stats(trades)
            label = f"MACD={'ON' if macd_on else 'OFF'} + Confluence≥{mc}"
            is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
            print_result(label, s, is_best)
            results.append((label, s, cfg))
    
    # ─── PHASE 7: EMA Entry Align ────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 7: Entry EMA Alignment + EMA Spread Entry")
    print("="*100)
    
    for ema_align in [True, False]:
        for spread_e in [0, 0.04, 0.08, 0.12]:
            cfg = {**BASE, 'require_entry_ema_align': ema_align, 'min_ema_spread_entry': spread_e}
            trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
            s = calc_stats(trades)
            label = f"EMA_Align={'ON' if ema_align else 'OFF'} Spread_1m={spread_e}"
            is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
            print_result(label, s, is_best)
            results.append((label, s, cfg))
    
    # ─── PHASE 8: Session Filter Hours ───────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 8: Session Filter (giờ skip)")
    print("="*100)
    
    skip_sets = [
        [], [3,4,7], [3,4,5,7], [1,2,3,4,7], [3,4,5,6,7],
        [0,1,2,3,4,5,6,7], [3,4,7,20,21,22,23],
        [2,3,4,5,6,7], [3,4,7,8],
    ]
    for sh in skip_sets:
        cfg = {**BASE, 'skip_hours': sh, 'use_session_filter': len(sh)>0}
        trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
        s = calc_stats(trades)
        label = f"Skip hours={sh if sh else 'NONE'}"
        is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
        print_result(label, s, is_best)
        results.append((label, s, cfg))
    
    # ─── PHASE 9: Cooldown ───────────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 9: Cooldown bars")
    print("="*100)
    
    for cd in [30, 45, 60, 90, 120, 180]:
        cfg = {**BASE, 'cooldown_bars': cd}
        trades = fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **cfg)
        s = calc_stats(trades)
        label = f"Cooldown = {cd} bars ({cd}m)"
        is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
        print_result(label, s, is_best)
        results.append((label, s, cfg))
    
    # ─── PHASE 10: ADX Threshold ─────────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 10: ADX Threshold (trend strength)")
    print("="*100)
    
    # Need to rebuild trend cache for different ADX values
    for adx_val in [0, 15, 20, 25, 30, 35]:
        tc = {}
        for i in range(21, len(df_15m_ind)):
            window = df_15m_ind.iloc[:i + 1]
            trend = detect_trend(window, min_ema_spread, min_adx=adx_val)
            tc[df_15m_ind.iloc[i]['time']] = trend
        t15 = np.array(sorted(tc.keys()))
        
        cfg = {**BASE}
        trades = fast_backtest(df_1m_ind, df_15m_ind, tc, t15, **cfg)
        s = calc_stats(trades)
        label = f"ADX threshold = {adx_val}"
        is_best = s['wr'] > baseline['wr'] and s['n'] >= 50
        print_result(label, s, is_best)
        results.append((label, s, cfg))
    
    # ─── PHASE 11: Best Combos (Top params from each phase) ──
    print(f"\n{'='*100}")
    print("  PHASE 11: TOP COMBOS (kết hợp params tốt nhất)")
    print("="*100)
    
    # Identify top performing individual changes
    # Sort by WR then PnL, must have n >= 50
    valid = [(l, s, c) for l, s, c in results if s['n'] >= 50]
    by_wr = sorted(valid, key=lambda x: (x[1]['wr'], x[1]['pnl']), reverse=True)
    
    print("\n  --- Top 10 by Win Rate (≥50 trades) ---")
    for i, (label, stats, cfg) in enumerate(by_wr[:10]):
        print_result(f"#{i+1} {label}", stats, stats['wr'] > baseline['wr'])
    
    by_pnl = sorted(valid, key=lambda x: (x[1]['pnl'], x[1]['wr']), reverse=True)
    print("\n  --- Top 10 by PnL (≥50 trades) ---")
    for i, (label, stats, cfg) in enumerate(by_pnl[:10]):
        print_result(f"#{i+1} {label}", stats, stats['pnl'] > baseline['pnl'])
    
    by_pf = sorted(valid, key=lambda x: (x[1]['pf'], x[1]['wr']), reverse=True)
    print("\n  --- Top 10 by Profit Factor (≥50 trades) ---")
    for i, (label, stats, cfg) in enumerate(by_pf[:10]):
        print_result(f"#{i+1} {label}", stats, stats['pf'] > baseline['pf'])
    
    # ─── PHASE 12: Build BEST config ─────────────────────────
    print(f"\n{'='*100}")
    print("  PHASE 12: BEST CONFIG CANDIDATES")
    print("="*100)
    
    # Take best WR config and best PnL config, test combos
    best_wr_cfg = by_wr[0][2] if by_wr else BASE
    best_pnl_cfg = by_pnl[0][2] if by_pnl else BASE
    
    # Balanced: prioritize WR but accept PnL trade-offs
    # Score = WR * 0.6 + PnL_normalized * 0.2 + PF_normalized * 0.2
    max_pnl = max(s['pnl'] for _, s, _ in valid) if valid else 1
    max_pf = max(s['pf'] for _, s, _ in valid) if valid else 1
    
    def composite_score(stats):
        return (stats['wr'] * 0.6 + 
                (stats['pnl'] / max(max_pnl, 0.01)) * 100 * 0.2 + 
                (stats['pf'] / max(max_pf, 0.01)) * 100 * 0.2)
    
    by_composite = sorted(valid, key=lambda x: composite_score(x[1]), reverse=True)
    
    print("\n  --- Top 10 COMPOSITE SCORE (WR×60% + PnL×20% + PF×20%) ---")
    for i, (label, stats, cfg) in enumerate(by_composite[:10]):
        score = composite_score(stats)
        print(f"  #{i+1} {label:45s} │ Score={score:.1f} │ {stats['n']:4d} trades │ WR={stats['wr']:5.1f}% │ PnL={stats['pnl']:+7.2f}% │ PF={stats['pf']:.2f}")
    
    # ─── SUMMARY ──────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'='*100}")
    print(f"  ✅ HOÀN TẤT — {len(results)} configs tested in {elapsed:.0f}s")
    print(f"{'='*100}")
    
    print(f"\n  📊 BASELINE:  {baseline['n']} trades │ WR={baseline['wr']:.1f}% │ PnL={baseline['pnl']:+.2f}% │ PF={baseline['pf']:.2f}")
    
    best = by_composite[0] if by_composite else None
    if best:
        bl, bs, bc = best
        print(f"  🏆 BEST:      {bs['n']} trades │ WR={bs['wr']:.1f}% │ PnL={bs['pnl']:+.2f}% │ PF={bs['pf']:.2f}")
        print(f"     Config:    {bl}")
        # Show what changed from baseline
        changes = []
        for k, v in bc.items():
            if k in BASE and BASE[k] != v:
                changes.append(f"{k}: {BASE[k]} → {v}")
        if changes:
            print(f"     Changes:   {', '.join(changes)}")
        
        delta_wr = bs['wr'] - baseline['wr']
        delta_pnl = bs['pnl'] - baseline['pnl']
        print(f"     Δ WR: {delta_wr:+.1f}% │ Δ PnL: {delta_pnl:+.2f}%")
