"""
Phân tích điểm chung của các lệnh THUA so với lệnh THẮNG.
Mục tiêu: tìm ngưỡng lọc tối ưu để loại bỏ lệnh thua mà không ảnh hưởng lệnh thắng.

Chạy: python analyze_losses.py
"""

import sys
import os
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import (
    load_cache, fetch_klines_batch, save_cache, filter_weekdays,
    run_backtest
)
from indicators import add_indicators
from strategy import detect_trend, detect_entry
from mexc_api import MexcAPI

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_data")
SEP = "=" * 68
DASH = "─" * 68


# ─── Chạy backtest mở rộng: bắt thêm indicators tại entry ──────────────────

def run_backtest_with_features(df_1m, df_15m, cfg):
    """Giống run_backtest nhưng bắt thêm toàn bộ indicator tại thời điểm entry."""

    params = dict(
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
        min_adx=cfg.get("min_adx", 20),
        use_macd_filter=cfg.get("use_macd_filter", True),
        use_willr_filter=cfg.get("use_willr_filter", True),
        willr_low=cfg.get("willr_low", -85),
        willr_high=cfg.get("willr_high", -15),
        use_atr_filter=cfg.get("use_atr_filter", True),
        use_rsi5_filter=cfg.get("use_rsi5_filter", True),
        rsi5_long_min=cfg.get("rsi5_long_min", 55),
        rsi5_short_max=cfg.get("rsi5_short_max", 45),
        min_atr_pct=cfg.get("min_atr_pct", 0.03),
        min_confluence=cfg.get("min_confluence", 3),
        use_stoch_filter=cfg.get("use_stoch_filter", True),
        use_session_filter=cfg.get("use_session_filter", False),
        skip_hours=cfg.get("skip_hours", []),
        use_trend_exit=cfg.get("use_trend_exit", False),
    )

    # Chạy backtest gốc
    trades, df_1m_ind, df_15m_ind = run_backtest(df_1m, df_15m, **params)

    if not trades:
        return pd.DataFrame(), df_1m_ind, df_15m_ind

    # Tính 15m ADX tại mỗi thời điểm entry
    times_15m = sorted(df_15m_ind['time'].tolist())

    def get_15m_bar_at(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        if idx < 0:
            return None
        t15 = times_15m[idx]
        rows = df_15m_ind[df_15m_ind['time'] == t15]
        return rows.iloc[-1] if not rows.empty else None

    # Chuẩn bị lookup 1m bars theo time
    df_1m_indexed = df_1m_ind.set_index('time')

    rows = []
    for t in trades:
        ts = t['entry_time']
        # 1m bar tại entry
        bar_1m = df_1m_indexed.loc[ts] if ts in df_1m_indexed.index else None
        # 15m bar tại entry
        bar_15m = get_15m_bar_at(ts)

        # Label: WIN hoặc LOSE
        is_win = t['result'] in ('TP', 'HALF_TP') or \
                 (t['result'] == 'TREND_EXIT' and t['pnl_pct'] >= 0)
        is_loss = t['result'] == 'SL' or \
                  (t['result'] == 'TREND_EXIT' and t['pnl_pct'] < 0)

        if not (is_win or is_loss):
            continue  # bỏ lệnh OPEN chưa đóng

        def g1(col):
            if bar_1m is None:
                return np.nan
            v = bar_1m.get(col, np.nan) if hasattr(bar_1m, 'get') else bar_1m[col] if col in bar_1m.index else np.nan
            return float(v) if pd.notna(v) else np.nan

        def g15(col):
            if bar_15m is None:
                return np.nan
            v = bar_15m.get(col, np.nan) if hasattr(bar_15m, 'get') else bar_15m[col] if col in bar_15m.index else np.nan
            return float(v) if pd.notna(v) else np.nan

        bb_range = g1('bb_upper') - g1('bb_lower')
        bb_pos = (g1('close') - g1('bb_lower')) / bb_range if bb_range > 0 else np.nan

        ema_spread_1m = abs(g1('ema_fast') - g1('ema_slow')) / bb_range if bb_range > 0 else np.nan
        bb_range_15m = g15('bb_upper') - g15('bb_lower')
        ema_spread_15m = abs(g15('ema_fast') - g15('ema_slow')) / bb_range_15m if bb_range_15m and bb_range_15m > 0 else np.nan

        hour = datetime.fromtimestamp(ts).hour
        weekday = datetime.fromtimestamp(ts).weekday()  # 0=Mon, 4=Fri

        rows.append({
            'entry_time': ts,
            'side': t['side'],
            'result': t['result'],
            'pnl_pct': t['pnl_pct'],
            'duration_min': t['duration'],
            'label': 'WIN' if is_win else 'LOSE',

            # 1m indicators
            'rsi5_1m':       g1('rsi5'),
            'willr_1m':      g1('willr'),
            'macd_hist_1m':  g1('macd_hist'),
            'macd_1m':       g1('macd'),
            'macd_sig_1m':   g1('macd_signal'),
            'atr_pct_1m':    g1('atr_pct'),
            'stoch_k_1m':    g1('stoch_k'),
            'stoch_d_1m':    g1('stoch_d'),
            'adx_1m':        g1('adx'),
            'bb_pos_1m':     bb_pos,
            'bb_width_1m':   g1('bb_width'),
            'ema_spread_1m': ema_spread_1m,
            'close_1m':      g1('close'),

            # 15m indicators
            'adx_15m':       g15('adx'),
            'rsi5_15m':      g15('rsi5'),
            'willr_15m':     g15('willr'),
            'macd_hist_15m': g15('macd_hist'),
            'bb_pos_15m':    (g15('close') - g15('bb_lower')) / bb_range_15m if bb_range_15m and bb_range_15m > 0 else np.nan,
            'ema_spread_15m': ema_spread_15m,

            # Context
            'hour':    hour,
            'weekday': weekday,
            'score':   t.get('score', np.nan),
        })

    return pd.DataFrame(rows), df_1m_ind, df_15m_ind


# ─── Phân tích feature ──────────────────────────────────────────────────────

def compare_groups(df: pd.DataFrame):
    wins  = df[df['label'] == 'WIN']
    loses = df[df['label'] == 'LOSE']
    n_win  = len(wins)
    n_lose = len(loses)

    print(f"\n{SEP}")
    print(f"  PHÂN TÍCH WIN vs LOSE")
    print(f"  Tổng: {len(df)} | WIN: {n_win} ({n_win/len(df)*100:.0f}%) | LOSE: {n_lose} ({n_lose/len(df)*100:.0f}%)")
    print(SEP)

    numeric_features = [
        ('rsi5_1m',       'RSI(5) 1m',                 None,  None),
        ('willr_1m',      'Williams%%R 1m',             None,  None),
        ('macd_hist_1m',  'MACD Histogram 1m',          None,  None),
        ('atr_pct_1m',    'ATR%% 1m',                   None,  None),
        ('stoch_k_1m',    'Stoch K 1m',                 None,  None),
        ('stoch_d_1m',    'Stoch D 1m',                 None,  None),
        ('adx_1m',        'ADX 1m',                     None,  None),
        ('bb_pos_1m',     'BB Position 1m (0=lower,1=upper)', None, None),
        ('bb_width_1m',   'BB Width 1m',                None,  None),
        ('ema_spread_1m', 'EMA Spread 1m (% of BB)',    None,  None),
        ('adx_15m',       'ADX 15m',                    None,  None),
        ('rsi5_15m',      'RSI(5) 15m',                 None,  None),
        ('willr_15m',     'Williams%%R 15m',            None,  None),
        ('macd_hist_15m', 'MACD Histogram 15m',         None,  None),
        ('bb_pos_15m',    'BB Position 15m',            None,  None),
        ('ema_spread_15m','EMA Spread 15m (% of BB)',   None,  None),
        ('duration_min',  'Thời gian nắm giữ (phút)',  None,  None),
    ]

    findings = []  # (separation_score, label, desc)

    print(f"\n{'─'*68}")
    print(f"  {'Feature':<28}  {'WIN mean':>9} {'LOSE mean':>9} {'Δ':>7}  {'Verdict'}")
    print(f"{'─'*68}")

    for col, label, _, _ in numeric_features:
        if col not in df.columns:
            continue
        w = wins[col].dropna()
        l = loses[col].dropna()
        if len(w) < 2 or len(l) < 2:
            continue

        wm, lm = w.mean(), l.mean()
        ws, ls = w.std(), l.std()
        pooled_std = ((ws**2 + ls**2) / 2) ** 0.5
        # Cohen's d — effect size
        d = abs(wm - lm) / pooled_std if pooled_std > 0 else 0

        diff = lm - wm  # dương = lose cao hơn win, âm = lose thấp hơn win

        # Label independence: tìm ngưỡng tối ưu theo median
        if wm > lm:
            direction = "LOSE thấp hơn ↓"
            sep_note = f"WIN khi >{lm:.2f}"
        else:
            direction = "LOSE cao hơn ↑"
            sep_note = f"WIN khi <{lm:.2f}"

        if d >= 0.5:
            verdict = f"*** ĐÁNG KỂ (d={d:.2f})"
            findings.append((d, col, label, wm, lm, direction, sep_note))
        elif d >= 0.3:
            verdict = f"*   VỪA (d={d:.2f})"
            findings.append((d * 0.5, col, label, wm, lm, direction, sep_note))
        else:
            verdict = f"    nhỏ (d={d:.2f})"

        print(f"  {label[:28]:<28}  {wm:9.3f} {lm:9.3f} {diff:+7.3f}  {verdict}")

    return wins, loses, findings


def analyze_hour_day(df: pd.DataFrame):
    print(f"\n{SEP}")
    print(f"  PHÂN BỐ THEO GIỜ (giờ UTC+7)")
    print(DASH)
    wins  = df[df['label'] == 'WIN']
    loses = df[df['label'] == 'LOSE']

    hour_stats = {}
    for _, row in df.iterrows():
        h = int(row['hour'])
        if h not in hour_stats:
            hour_stats[h] = {'win': 0, 'lose': 0}
        hour_stats[h][row['label'].lower()] += 1

    bad_hours = []
    print(f"  {'Giờ':>5}  {'Tổng':>5}  {'WIN':>5}  {'LOSE':>5}  {'WR%':>6}  Note")
    for h in sorted(hour_stats.keys()):
        s = hour_stats[h]
        total = s['win'] + s['lose']
        wr = s['win'] / total * 100 if total > 0 else 0
        note = ""
        if total >= 3 and wr < 35:
            note = "<-- GIỜ XẤU"
            bad_hours.append(h)
        elif total >= 3 and wr >= 65:
            note = "<-- GIỜ TỐT"
        print(f"  {h:02d}:00  {total:5d}  {s['win']:5d}  {s['lose']:5d}  {wr:6.1f}%  {note}")

    return bad_hours


def analyze_side(df: pd.DataFrame):
    print(f"\n{SEP}")
    print(f"  PHÂN BỐ LONG vs SHORT")
    print(DASH)
    for side in ['LONG', 'SHORT']:
        sub = df[df['side'] == side]
        if sub.empty:
            continue
        w = (sub['label'] == 'WIN').sum()
        l = (sub['label'] == 'LOSE').sum()
        wr = w / len(sub) * 100 if len(sub) > 0 else 0
        avg_pnl = sub['pnl_pct'].mean()
        print(f"  {side:>5}: {len(sub):3d} lệnh | WIN={w} LOSE={l} | WR={wr:.1f}% | avgPnL={avg_pnl:+.3f}%")


def find_optimal_thresholds(df, findings):
    """Với mỗi feature quan trọng, tìm ngưỡng cắt tốt nhất."""
    print(f"\n{SEP}")
    print(f"  TÌM NGƯỠNG LỌC TỐI ƯU (loại MAX lệnh thua, giữ MAX lệnh thắng)")
    print(DASH)

    wins  = df[df['label'] == 'WIN']
    loses = df[df['label'] == 'LOSE']
    n_win  = len(wins)
    n_lose = len(loses)

    recommendations = []

    for d_score, col, label, wm, lm, direction, _ in sorted(findings, reverse=True)[:8]:
        series_w = wins[col].dropna()
        series_l = loses[col].dropna()
        if len(series_w) < 2 or len(series_l) < 2:
            continue

        best_thresh = None
        best_score  = -1

        # Tìm ngưỡng tối ưu: maximize (survive_win% + eliminate_lose%)
        # Thử 20 điểm chia đều trong khoảng data
        all_vals = pd.concat([series_w, series_l]).dropna().sort_values()
        percentiles = np.linspace(10, 90, 20)
        candidates = all_vals.quantile(percentiles / 100).unique()

        for thresh in candidates:
            if wm > lm:
                # WIN thường cao hơn → filter: bỏ lệnh khi col < thresh
                eliminate_lose = (series_l < thresh).mean()
                survive_win    = (series_w >= thresh).mean()
            else:
                # WIN thường thấp hơn → filter: bỏ lệnh khi col > thresh
                eliminate_lose = (series_l > thresh).mean()
                survive_win    = (series_w <= thresh).mean()

            score = eliminate_lose + survive_win
            if score > best_score:
                best_score  = score
                best_thresh = thresh
                best_elim   = eliminate_lose
                best_surv   = survive_win

        if best_thresh is None:
            continue

        op = ">=" if wm > lm else "<="
        op_inv = "<" if wm > lm else ">"

        eliminate_count = int(round(best_elim * n_lose))
        survive_count   = int(round(best_surv * n_win))
        kill_win        = n_win - survive_count

        # Chỉ đề xuất nếu loại được >=20% lệnh thua mà giữ được >=70% lệnh thắng
        if best_elim >= 0.2 and best_surv >= 0.70:
            recommendations.append({
                'col': col, 'label': label, 'threshold': best_thresh,
                'op': op, 'op_inv': op_inv,
                'elim_lose_pct': best_elim * 100,
                'surv_win_pct': best_surv * 100,
                'eliminate_count': eliminate_count,
                'survive_count': survive_count,
                'kill_win': kill_win,
                'd_score': d_score,
            })

            print(f"\n  [{label}]")
            print(f"    Ngưỡng đề xuất:  {col} {op} {best_thresh:.3f}")
            print(f"    Loại lệnh THUA:  {eliminate_count}/{n_lose} ({best_elim*100:.0f}%)")
            print(f"    Giữ lệnh THẮNG:  {survive_count}/{n_win} ({best_surv*100:.0f}%)")
            print(f"    Hy sinh lệnh thắng: {kill_win} ({(1-best_surv)*100:.0f}%) — có thể chấp nhận nếu WR tổng tăng")

    return recommendations


def simulate_new_winrate(df, recommendations):
    """Giả lập WR mới nếu áp dụng đồng thời các filter."""
    if not recommendations:
        return
    print(f"\n{SEP}")
    print(f"  MÔ PHỎNG WR NẾU ÁP DỤNG CÁC FILTER MỚI")
    print(DASH)

    remaining = df.copy()
    original_n = len(remaining)
    original_wr = (remaining['label'] == 'WIN').sum() / original_n * 100

    for r in recommendations:
        col = r['col']
        thresh = r['threshold']
        if col not in remaining.columns:
            continue
        if r['op'] == '>=':
            remaining = remaining[remaining[col].isna() | (remaining[col] >= thresh)]
        else:
            remaining = remaining[remaining[col].isna() | (remaining[col] <= thresh)]

    after_n  = len(remaining)
    after_wr = (remaining['label'] == 'WIN').sum() / after_n * 100 if after_n > 0 else 0

    removed = original_n - after_n
    removed_wins  = (df['label'] == 'WIN').sum()  - (remaining['label'] == 'WIN').sum()
    removed_loses = (df['label'] == 'LOSE').sum() - (remaining['label'] == 'LOSE').sum()

    print(f"  Trước filter:   {original_n} lệnh | WR = {original_wr:.1f}%")
    print(f"  Đã loại:        {removed} lệnh (thắng bị loại: {removed_wins}, thua bị loại: {removed_loses})")
    print(f"  Sau filter:     {after_n} lệnh | WR = {after_wr:.1f}%")
    print(f"  Delta WR:       {after_wr - original_wr:+.1f}%")


def analyze_reason_tags(df):
    """So sánh loại trigger (reason text) giữa WIN và LOSE."""
    print(f"\n{SEP}")
    print(f"  PHÂN TÍCH THEO TRIGGER TYPE (từ cột reason)")
    print(DASH)

    # Extract tags từ score nếu có
    score_stats = df.groupby(['score', 'label']).size().unstack(fill_value=0)
    if 'WIN' in score_stats.columns and 'LOSE' in score_stats.columns:
        score_stats['total'] = score_stats['WIN'] + score_stats['LOSE']
        score_stats['wr'] = score_stats['WIN'] / score_stats['total'] * 100
        score_stats = score_stats.sort_index()
        print(f"\n  Theo Confluence Score:")
        print(f"  {'Score':>7}  {'WIN':>5}  {'LOSE':>5}  {'Total':>5}  {'WR%':>6}")
        for sc, row in score_stats.iterrows():
            print(f"  {sc:7.0f}  {int(row.get('WIN',0)):5d}  {int(row.get('LOSE',0)):5d}  {int(row['total']):5d}  {row['wr']:6.1f}%")


def print_summary(findings, bad_hours, recommendations, df):
    wins  = df[df['label'] == 'WIN']
    loses = df[df['label'] == 'LOSE']

    print(f"\n{SEP}")
    print(f"  TÓM TẮT PHÂN TÍCH — ĐIỂM CHUNG CỦA LỆNH THUA")
    print(SEP)

    if not findings and not bad_hours and not recommendations:
        print("  Không tìm được pattern rõ ràng phân biệt WIN/LOSE.")
        print("  Dataset có thể quá ít lệnh để kết luận.")
        return

    print(f"\n  A. CHỈ BÁO KHÁC BIỆT RÕ RÀNG (effect size ≥ 0.3):")
    if findings:
        for d, col, label, wm, lm, direction, sep_note in sorted(findings, reverse=True):
            print(f"     • [{label}]  WIN avg={wm:.2f}  LOSE avg={lm:.2f}  → {direction}")
            print(f"       Gợi ý filter: {sep_note}")
    else:
        print("     Không có feature nào khác biệt đủ lớn.")

    print(f"\n  B. GIỜ GIAO DỊCH XẤU (WR < 35% và ≥ 3 lệnh):")
    if bad_hours:
        print(f"     Những giờ nên SKIP: {sorted(bad_hours)}")
        print(f"     Thêm vào config 'skip_hours': {sorted(bad_hours)}")
    else:
        print("     Không có giờ nào đủ xấu để loại bỏ.")

    print(f"\n  C. BỘ LỌC ĐỀ XUẤT (loại ≥20% thua, giữ ≥70% thắng):")
    if recommendations:
        for r in sorted(recommendations, key=lambda x: -x['elim_lose_pct']):
            print(f"     • {r['col']} {r['op']} {r['threshold']:.3f}")
            print(f"       → Loại {r['elim_lose_pct']:.0f}% lệnh thua, giữ {r['surv_win_pct']:.0f}% lệnh thắng")
    else:
        print("     Không tìm được ngưỡng đủ hiệu quả.")

    print(f"\n  D. LONG vs SHORT:")
    for side in ['LONG', 'SHORT']:
        sub = df[df['side'] == side]
        if not sub.empty:
            wr = (sub['label'] == 'WIN').sum() / len(sub) * 100
            avg = sub['pnl_pct'].mean()
            print(f"     {side}: WR={wr:.1f}% avgPnL={avg:+.3f}% ({len(sub)} lệnh)")


# ─── MAIN ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = {}
    if os.path.exists("config.json"):
        with open("config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

    symbol   = cfg.get("symbol", "XAUT_USDT")
    trend_tf = cfg.get("trend_timeframe", "15m")
    entry_tf = cfg.get("entry_timeframe", "1m")

    print(SEP)
    print("  PHÂN TÍCH LỆNH THUA — TÌM PATTERN LỌC")
    print(f"  Symbol: {symbol} | Trend: {trend_tf} | Entry: {entry_tf}")
    print(SEP)

    # Load data
    df_trend = load_cache(symbol, trend_tf)
    df_entry = load_cache(symbol, entry_tf)

    if df_trend.empty or df_entry.empty:
        print("\n📡 Không có cache — đang tải data từ API...")
        api = MexcAPI(proxy=cfg.get("proxy", ""))
        end_ts   = int(time.time())
        start_ts = end_ts - 30 * 86400
        df_trend = fetch_klines_batch(api, symbol, trend_tf, start_ts, end_ts)
        df_entry = fetch_klines_batch(api, symbol, entry_tf, start_ts, end_ts)
        if not df_trend.empty:
            save_cache(df_trend, symbol, trend_tf)
        if not df_entry.empty:
            save_cache(df_entry, symbol, entry_tf)
    else:
        print(f"\n📦 Dùng cache: {len(df_entry)} nến {entry_tf}, {len(df_trend)} nến {trend_tf}")

    df_entry = filter_weekdays(df_entry)
    df_trend = filter_weekdays(df_trend)

    print("\n⏳ Đang chạy backtest mở rộng...")
    df_feat, df_1m_ind, df_15m_ind = run_backtest_with_features(df_entry, df_trend, cfg)

    if df_feat.empty:
        print("\n❌ Không đủ lệnh để phân tích (cần ít nhất 5 WIN + 5 LOSE).")
        sys.exit(0)

    completed = df_feat[df_feat['label'].isin(['WIN', 'LOSE'])]
    n_win  = (completed['label'] == 'WIN').sum()
    n_lose = (completed['label'] == 'LOSE').sum()

    if n_win < 3 or n_lose < 3:
        print(f"\n⚠️  Quá ít lệnh: WIN={n_win}, LOSE={n_lose}. Cần ít nhất 3 mỗi loại.")
        sys.exit(0)

    print(f"✅ Có {n_win} WIN và {n_lose} LOSE để phân tích.")

    # Phân tích
    wins, loses, findings = compare_groups(completed)
    bad_hours = analyze_hour_day(completed)
    analyze_side(completed)
    analyze_reason_tags(completed)
    recommendations = find_optimal_thresholds(completed, findings)
    simulate_new_winrate(completed, recommendations)
    print_summary(findings, bad_hours, recommendations, completed)

    print(f"\n{SEP}")
    print(f"  PHÂN TÍCH HOÀN TẤT")
    print(SEP)
