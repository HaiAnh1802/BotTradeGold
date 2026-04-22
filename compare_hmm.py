"""
A/B Comparison: Bot WITHOUT HMM vs Bot WITH HMM Regime Detection.
Runs same backtest config on same data, toggles use_hmm_regime.
"""

import json
import sys
import time
import os
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mexc_api import MexcAPI
from backtest import fetch_klines_batch, filter_weekdays, run_backtest, analyze_trades, load_cache, save_cache


def run_comparison():
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    symbol = cfg.get("symbol", "XAUT_USDT")
    trend_tf = cfg.get("trend_timeframe", "15m")
    entry_tf = cfg.get("entry_timeframe", "1m")

    print("=" * 70)
    print("  A/B TEST: NO HMM  vs  WITH HMM REGIME DETECTION")
    print(f"  Symbol: {symbol} | Trend: {trend_tf} | Entry: {entry_tf}")
    print("=" * 70)

    # Fetch data
    api = MexcAPI(proxy=cfg.get("proxy", ""))
    end_ts = int(time.time())
    start_ts = end_ts - 30 * 86400

    df_trend = load_cache(symbol, trend_tf)
    df_entry = load_cache(symbol, entry_tf)

    if df_trend.empty or df_entry.empty:
        print("\n📡 Fetching data from API...")
        df_trend = fetch_klines_batch(api, symbol, trend_tf, start_ts, end_ts)
        df_entry = fetch_klines_batch(api, symbol, entry_tf, start_ts, end_ts)
        if df_trend.empty or df_entry.empty:
            print("❌ Failed to fetch data!")
            return
        save_cache(df_trend, symbol, trend_tf)
        save_cache(df_entry, symbol, entry_tf)
    else:
        print(f"\n📦 Using cached data: {len(df_trend)} {trend_tf}, {len(df_entry)} {entry_tf}")

    df_entry = filter_weekdays(df_entry)
    df_trend = filter_weekdays(df_trend)
    print(f"📅 After weekday filter: {len(df_entry)} {entry_tf}, {len(df_trend)} {trend_tf}\n")

    # Common params
    common = dict(
        tp_factor=cfg.get("tp_factor", 1.0),
        sl_factor=cfg.get("sl_factor", 0.5),
        min_rr=cfg.get("min_rr_ratio", 1.5),
        ema_fast=cfg.get("ema_fast", 5),
        ema_mid=cfg.get("ema_mid", 10),
        ema_slow=cfg.get("ema_slow", 20),
        bb_period=cfg.get("bb_period", 20),
        bb_std=cfg.get("bb_std", 2.0),
        cooldown_bars=cfg.get("cooldown", 60),
        min_ema_spread=cfg.get("min_ema_spread", 0.15),
        min_ema_spread_entry=cfg.get("min_ema_spread_entry", 0.0),
        min_bb_width=cfg.get("min_bb_width", 0),
        min_adx=cfg.get("min_adx", 20),
        use_macd_filter=cfg.get("use_macd_filter", False),
        use_willr_filter=cfg.get("use_willr_filter", True),
        willr_low=cfg.get("willr_low", -85),
        willr_high=cfg.get("willr_high", -15),
        use_atr_filter=cfg.get("use_atr_filter", True),
        use_rsi5_filter=cfg.get("use_rsi5_filter", True),
        rsi5_long_min=cfg.get("rsi5_long_min", 55),
        rsi5_short_max=cfg.get("rsi5_short_max", 45),
        min_atr_pct=cfg.get("min_atr_pct", 0.1),
        require_entry_ema_align=cfg.get("require_entry_ema_align", False),
        min_confluence=cfg.get("min_confluence", 4),
        use_stoch_filter=cfg.get("use_stoch_filter", True),
        require_ema_1m_strict=cfg.get("require_ema_1m_strict", False),
        use_session_filter=cfg.get("use_session_filter", True),
        skip_hours=cfg.get("skip_hours", [3, 4, 7]),
        use_trend_exit=cfg.get("use_trend_exit", True),
    )

    # ─── Run A: NO HMM ────────────────────────────────────────
    print("🅰️  Running backtest WITHOUT HMM...")
    trades_a, _, _ = run_backtest(
        df_entry.copy(), df_trend.copy(),
        **common,
        use_hmm_regime=False
    )
    stats_a = analyze_trades(trades_a)

    # ─── Run B: HMM hard block RANGING, soft +1 confluence for VOLATILE ──
    print("\n🅱️  Running HMM: block RANGING + soft VOLATILE (+1 confluence)...")
    trades_b, _, _ = run_backtest(
        df_entry.copy(), df_trend.copy(),
        **common,
        use_hmm_regime=True,
        hmm_n_states=3,
        hmm_lookback=cfg.get("hmm_lookback", 500),
        hmm_retrain_bars=cfg.get("hmm_retrain_bars", 100),
        hmm_allow_volatile=False  # block RANGING, +1 for VOLATILE
    )
    stats_b = analyze_trades(trades_b)

    # ─── Run C: HMM all soft (raise confluence for both RANGING+VOLATILE) ─
    print("\n🅲  Running HMM: soft only (+2 RANGING, +1 VOLATILE)...")
    trades_c, _, _ = run_backtest(
        df_entry.copy(), df_trend.copy(),
        **common,
        use_hmm_regime=True,
        hmm_n_states=3,
        hmm_lookback=cfg.get("hmm_lookback", 500),
        hmm_retrain_bars=cfg.get("hmm_retrain_bars", 100),
        hmm_allow_volatile=True  # soft mode: +2 RANGING, normal for VOLATILE
    )
    stats_c = analyze_trades(trades_c)

    # ─── Print comparison ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("  📊 A/B/C COMPARISON RESULTS")
    print("=" * 70)

    def safe_get(s, key, default=0):
        return s.get(key, default) if s else default

    def compute_wr(trades):
        if not trades:
            return 0.0
        wins = sum(1 for t in trades if t.get('pnl_pct', 0) > 0)
        return wins / len(trades) * 100

    metrics = [
        ("Total Trades",   len(trades_a),                     len(trades_b),                     len(trades_c)),
        ("Win Rate (%)",   compute_wr(trades_a),              compute_wr(trades_b),              compute_wr(trades_c)),
        ("Total PnL (%)",  safe_get(stats_a, 'total_pnl'),    safe_get(stats_b, 'total_pnl'),    safe_get(stats_c, 'total_pnl')),
        ("Avg PnL/trade",  safe_get(stats_a, 'avg_pnl'),      safe_get(stats_b, 'avg_pnl'),      safe_get(stats_c, 'avg_pnl')),
        ("Profit Factor",  safe_get(stats_a, 'profit_factor'), safe_get(stats_b, 'profit_factor'), safe_get(stats_c, 'profit_factor')),
        ("Max Drawdown",   safe_get(stats_a, 'max_drawdown'),  safe_get(stats_b, 'max_drawdown'),  safe_get(stats_c, 'max_drawdown')),
    ]

    print(f"\n{'Metric':<20} {'NO HMM':>10} {'HMM strict':>10} {'HMM loose':>10}")
    print("─" * 55)

    for row in metrics:
        name = row[0]
        vals = row[1:]
        if isinstance(vals[0], float):
            print(f"{name:<20} {vals[0]:>10.2f} {vals[1]:>10.2f} {vals[2]:>10.2f}")
        else:
            print(f"{name:<20} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10}")

    # ─── Per-side breakdown ───────────────────────────────────
    for label in ["LONG", "SHORT"]:
        for tag, trades_x in [("A", trades_a), ("B_strict", trades_b), ("C_loose", trades_c)]:
            side_x = [t for t in trades_x if t['side'] == label]
            win_x = [t for t in side_x if t.get('pnl_pct', 0) > 0]
            wr = len(win_x)/len(side_x)*100 if side_x else 0
            pnl = sum(t.get('pnl_pct', 0) for t in side_x)
            if tag == "A":
                print(f"\n  {label}:")
            print(f"    {tag:>10}: {len(side_x):>3} trades | WR: {wr:>5.1f}% | PnL: {pnl:>+7.2f}%")

    # ─── Blocked trade analysis for each variant ──────────────
    a_times = {t['entry_time'] for t in trades_a}
    for tag, trades_x in [("B (strict)", trades_b), ("C (loose)", trades_c)]:
        x_times = {t['entry_time'] for t in trades_x}
        blocked = [t for t in trades_a if t['entry_time'] not in x_times]
        if blocked:
            win_b = [t for t in blocked if t.get('pnl_pct', 0) > 0]
            lose_b = [t for t in blocked if t.get('pnl_pct', 0) <= 0]
            pnl_b = sum(t.get('pnl_pct', 0) for t in blocked)
            filt_pct = len(blocked)/len(trades_a)*100 if trades_a else 0
            print(f"\n  📋 {tag} filtered {len(blocked)} trades ({filt_pct:.1f}%): "
                  f"Win={len(win_b)} Lose={len(lose_b)} PnL={pnl_b:+.2f}%")

    # ─── Verdict ──────────────────────────────────────────────
    print(f"\n{'='*70}")
    best = "A (no HMM)"
    best_pnl = safe_get(stats_a, 'total_pnl')
    best_wr = compute_wr(trades_a)
    for tag, st, tr in [("B (HMM hard)", stats_b, trades_b), ("C (HMM soft)", stats_c, trades_c)]:
        pnl = safe_get(st, 'total_pnl')
        wr = compute_wr(tr)
        if pnl > best_pnl or (pnl == best_pnl and wr > best_wr):
            best = tag
            best_pnl = pnl
            best_wr = wr
    print(f"  🏆 Best variant: {best} (PnL={best_pnl:.2f}%, WR={best_wr:.1f}%)")
    print(f"{'='*70}")


if __name__ == "__main__":
    run_comparison()
