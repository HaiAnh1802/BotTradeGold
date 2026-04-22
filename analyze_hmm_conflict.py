"""
Phân tích HMM conflict: So sánh trades WITH vs WITHOUT HMM,
xem HMM block những trade nào, chất lượng ra sao.
"""
import sys, os, json
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import load_cache, filter_weekdays, run_backtest, analyze_trades

# Load config
with open("config.json", encoding="utf-8") as f:
    cfg = json.load(f)

# Load cached data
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
    min_confluence=cfg.get("min_confluence", 4),
    use_stoch_filter=cfg.get("use_stoch_filter", True),
    use_session_filter=cfg.get("use_session_filter", True),
    skip_hours=cfg.get("skip_hours", [3, 4, 7]),
    use_trend_exit=cfg.get("use_trend_exit", True),
)

hmm_params = dict(
    hmm_n_states=cfg.get("hmm_n_states", 3),
    hmm_lookback=cfg.get("hmm_lookback", 500),
    hmm_retrain_bars=cfg.get("hmm_retrain_bars", 100),
    hmm_allow_volatile=cfg.get("hmm_allow_volatile", False),
)

print("=" * 65)
print("  HMM CONFLICT ANALYSIS")
print("=" * 65)

# A: NO HMM
print("\n🅰️  Baseline (no HMM)...")
trades_a, _, _ = run_backtest(df_1m.copy(), df_15m.copy(), use_hmm_regime=False, **common)
stats_a = analyze_trades(trades_a)

# B: WITH HMM
print("\n🅱️  With HMM...")
trades_b, _, _ = run_backtest(df_1m.copy(), df_15m.copy(), use_hmm_regime=True, **common, **hmm_params)
stats_b = analyze_trades(trades_b)

# ─── So sánh tổng quan ──────────────────────────────────
print("\n" + "=" * 65)
print("  📊 TỔNG QUAN")
print("=" * 65)

def print_row(label, trades, stats):
    total = len(trades)
    wr = stats.get("winrate", 0)
    pnl = stats.get("total_pnl", 0)
    pf = stats.get("profit_factor", 0)
    dd = stats.get("max_drawdown", 0)
    print(f"  {label:<20s}  Trades={total:>3d}  WR={wr:>5.1f}%  PnL={pnl:>+7.2f}%  PF={pf:>5.2f}  DD={dd:>5.2f}%")

print_row("A: No HMM", trades_a, stats_a)
print_row("B: With HMM", trades_b, stats_b)

# ─── Tìm trades bị HMM block (có trong A nhưng không có trong B) ──
set_a = {t['entry_time'] for t in trades_a}
set_b = {t['entry_time'] for t in trades_b}

blocked_times = set_a - set_b   # trades bị block bởi HMM
new_times = set_b - set_a       # trades mới do HMM (thay đổi confluence)
common_times = set_a & set_b    # trades chung

blocked_trades = [t for t in trades_a if t['entry_time'] in blocked_times]
new_trades = [t for t in trades_b if t['entry_time'] in new_times]

print(f"\n  Trades chung:       {len(common_times)}")
print(f"  Trades bị HMM BLOCK: {len(blocked_trades)}")
print(f"  Trades MỚI do HMM:   {len(new_trades)}")

# ─── Chi tiết trades bị block ────────────────────────────
if blocked_trades:
    print(f"\n{'─'*65}")
    print(f"  🚫 TRADES BỊ HMM BLOCK ({len(blocked_trades)})")
    print(f"{'─'*65}")
    
    from datetime import datetime
    
    wins_blocked = [t for t in blocked_trades if t.get('result') in ('TP', 'HALF_TP') or (t.get('result') == 'TREND_EXIT' and t.get('pnl_pct', 0) >= 0)]
    losses_blocked = [t for t in blocked_trades if t.get('result') == 'SL' or (t.get('result') == 'TREND_EXIT' and t.get('pnl_pct', 0) < 0)]
    
    total_blocked = len(blocked_trades)
    wr_blocked = len(wins_blocked) / total_blocked * 100 if total_blocked > 0 else 0
    pnl_blocked = sum(t.get('pnl_pct', 0) for t in blocked_trades)
    
    print(f"  Tổng: {total_blocked}  |  Win: {len(wins_blocked)}  |  Loss: {len(losses_blocked)}  |  WR: {wr_blocked:.1f}%  |  PnL: {pnl_blocked:+.2f}%")
    
    # Phân tích theo regime
    regime_stats = {}
    for t in blocked_trades:
        regime = t.get('regime', 'N/A')
        if regime not in regime_stats:
            regime_stats[regime] = {'total': 0, 'wins': 0, 'pnl': 0}
        regime_stats[regime]['total'] += 1
        if t.get('result') in ('TP', 'HALF_TP') or (t.get('result') == 'TREND_EXIT' and t.get('pnl_pct', 0) >= 0):
            regime_stats[regime]['wins'] += 1
        regime_stats[regime]['pnl'] += t.get('pnl_pct', 0)
    
    # Blocked trades don't have regime from HMM run, so check what regime they WOULD be in
    # Re-run HMM to get regime for those times
    from regime_detector import RegimeDetector
    from indicators import add_indicators
    import numpy as np
    
    df_15m_ind = add_indicators(df_15m.copy(), cfg.get("ema_fast", 5), cfg.get("ema_mid", 10), cfg.get("ema_slow", 20))
    detector = RegimeDetector(n_states=hmm_params['hmm_n_states'], 
                               lookback=hmm_params['hmm_lookback'],
                               retrain_interval=hmm_params['hmm_retrain_bars'])
    regime_series = detector.get_regime_series(df_15m_ind)
    
    # Build regime lookup
    times_15m = sorted(df_15m_ind['time'].values)
    regime_lookup = {}
    for idx in range(len(df_15m_ind)):
        regime_lookup[df_15m_ind.iloc[idx]['time']] = regime_series.iloc[idx]
    
    def get_regime_for(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        if idx < 0:
            return "UNKNOWN"
        return regime_lookup.get(times_15m[idx], "UNKNOWN")
    
    # Classify blocked trades by regime
    regime_blocked = {}
    for t in blocked_trades:
        regime = get_regime_for(t['entry_time'])
        if regime not in regime_blocked:
            regime_blocked[regime] = {'total': 0, 'wins': 0, 'losses': 0, 'pnl': 0}
        regime_blocked[regime]['total'] += 1
        if t.get('result') in ('TP', 'HALF_TP') or (t.get('result') == 'TREND_EXIT' and t.get('pnl_pct', 0) >= 0):
            regime_blocked[regime]['wins'] += 1
        else:
            regime_blocked[regime]['losses'] += 1
        regime_blocked[regime]['pnl'] += t.get('pnl_pct', 0)
    
    print(f"\n  Blocked trades phân theo Regime (HMM label):")
    for regime in ['RANGING', 'VOLATILE', 'TRENDING', 'UNKNOWN']:
        if regime in regime_blocked:
            s = regime_blocked[regime]
            wr = s['wins'] / s['total'] * 100 if s['total'] > 0 else 0
            print(f"    {regime:<12s}  {s['total']:>3d} trades  |  W={s['wins']}  L={s['losses']}  WR={wr:.1f}%  PnL={s['pnl']:+.2f}%")
    
    # ─── Chi tiết từng trade bị block ────────────────────
    print(f"\n  Chi tiết trades bị block:")
    print(f"  {'#':>3s}  {'Side':<5s}  {'Entry Time':<18s}  {'Regime':<10s}  {'Result':<10s}  {'PnL%':>7s}  {'Score':>5s}  Reason")
    print(f"  {'─'*120}")
    
    for i, t in enumerate(sorted(blocked_trades, key=lambda x: x['entry_time'])):
        regime = get_regime_for(t['entry_time'])
        dt = datetime.fromtimestamp(t['entry_time']).strftime('%m/%d %H:%M')
        result = t.get('result', '?')
        pnl = t.get('pnl_pct', 0)
        score = t.get('score', 0)
        reason = t.get('reason', '')[:50]
        side = t.get('side', '?')
        
        # Color indicator
        indicator = "✅" if pnl >= 0 else "❌"
        print(f"  {i+1:>3d}  {side:<5s}  {dt:<18s}  {regime:<10s}  {result:<10s}  {pnl:>+6.2f}%  {score:>5d}  {indicator} {reason}")

# ─── Phân tích trades existing (chung) ────────────────────
print(f"\n{'─'*65}")
print(f"  📊 TRADES CHUNG: So sánh kết quả A vs B")
print(f"{'─'*65}")

common_a = [t for t in trades_a if t['entry_time'] in common_times]
common_b = [t for t in trades_b if t['entry_time'] in common_times]

wins_a = sum(1 for t in common_a if t.get('result') in ('TP', 'HALF_TP') or (t.get('result') == 'TREND_EXIT' and t.get('pnl_pct', 0) >= 0))
wins_b = sum(1 for t in common_b if t.get('result') in ('TP', 'HALF_TP') or (t.get('result') == 'TREND_EXIT' and t.get('pnl_pct', 0) >= 0))
pnl_a = sum(t.get('pnl_pct', 0) for t in common_a)
pnl_b = sum(t.get('pnl_pct', 0) for t in common_b)

print(f"  Trades: {len(common_times)}")
print(f"  A (no HMM):   Win={wins_a}  WR={wins_a/len(common_a)*100:.1f}%  PnL={pnl_a:+.2f}%")
print(f"  B (with HMM):  Win={wins_b}  WR={wins_b/len(common_b)*100:.1f}%  PnL={pnl_b:+.2f}%")

# Các trades khác nhau kết quả giữa A và B
diff_results = []
a_by_time = {t['entry_time']: t for t in common_a}
b_by_time = {t['entry_time']: t for t in common_b}

for ts in common_times:
    ta = a_by_time[ts]
    tb = b_by_time[ts]
    if ta.get('result') != tb.get('result'):
        diff_results.append((ta, tb))

if diff_results:
    print(f"\n  ⚠️  {len(diff_results)} trades có kết quả KHÁC nhau giữa A và B:")
    print(f"  (Do HMM thay đổi effective_confluence → entry khác nhẹ)")
    for ta, tb in diff_results[:10]:
        dt = datetime.fromtimestamp(ta['entry_time']).strftime('%m/%d %H:%M')
        print(f"    {dt}  {ta['side']}  A:{ta['result']}({ta.get('pnl_pct',0):+.2f}%)  →  B:{tb['result']}({tb.get('pnl_pct',0):+.2f}%)")

# ─── Conflict summary ────────────────────────────────────
print(f"\n{'='*65}")
print(f"  🔍 KẾT LUẬN")
print(f"{'='*65}")

if blocked_trades:
    good_blocks = sum(1 for t in blocked_trades if t.get('pnl_pct', 0) < 0)
    bad_blocks = sum(1 for t in blocked_trades if t.get('pnl_pct', 0) >= 0)
    pnl_saved = sum(t.get('pnl_pct', 0) for t in blocked_trades if t.get('pnl_pct', 0) < 0)
    pnl_missed = sum(t.get('pnl_pct', 0) for t in blocked_trades if t.get('pnl_pct', 0) >= 0)
    
    print(f"\n  HMM đã block {len(blocked_trades)} trades:")
    print(f"    ✅ Block đúng (tránh loss):  {good_blocks} trades, PnL tránh được: {pnl_saved:+.2f}%")
    print(f"    ❌ Block sai (miss profit):   {bad_blocks} trades, PnL bỏ lỡ: {pnl_missed:+.2f}%")
    
    net_benefit = abs(pnl_saved) - pnl_missed
    print(f"\n  Net benefit HMM blocking: {net_benefit:+.2f}%")
    
    if net_benefit > 0:
        print(f"  → HMM CÓ LỢI: tiết kiệm {net_benefit:.2f}% từ việc block trade xấu")
    else:
        print(f"  → HMM GÂY HẠI: mất {abs(net_benefit):.2f}% từ việc block trade tốt")

    # Phân tích conflict với từng filter
    print(f"\n  Conflict HMM vs Filters (trong blocked trades):")
    
    filter_stats = {
        'RSI5': {'field': 'rsi5', 'count': 0, 'wins': 0},
        'WillR': {'field': 'willr', 'count': 0, 'wins': 0},
        'ADX': {'field': 'adx', 'count': 0, 'wins': 0},
        'ATR': {'field': 'atr_pct', 'count': 0, 'wins': 0},
        'Stoch K': {'field': 'stoch_k', 'count': 0, 'wins': 0},
    }
    
    for t in blocked_trades:
        is_win = t.get('pnl_pct', 0) >= 0
        score = t.get('score', 0)
        
        # High-confluence trades that got blocked
        if score >= 5:
            filter_stats['RSI5']['count'] += 1
            if is_win:
                filter_stats['RSI5']['wins'] += 1
    
    # Score distribution of blocked trades
    score_dist = {}
    for t in blocked_trades:
        s = t.get('score', 0)
        if s not in score_dist:
            score_dist[s] = {'total': 0, 'wins': 0}
        score_dist[s]['total'] += 1
        if t.get('pnl_pct', 0) >= 0:
            score_dist[s]['wins'] += 1
    
    print(f"\n  Score distribution của blocked trades:")
    for s in sorted(score_dist.keys()):
        d = score_dist[s]
        wr = d['wins'] / d['total'] * 100 if d['total'] > 0 else 0
        print(f"    Score={s}: {d['total']} trades, WR={wr:.1f}%  {'⚠️ HIGH WR bị block!' if wr > 65 else ''}")
else:
    print("\n  HMM không block trade nào.")

print()
