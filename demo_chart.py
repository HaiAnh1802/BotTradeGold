"""
Demo Chart — Mô phỏng 6 lệnh (3 thắng, 3 thua) với điểm vào lệnh, TP, SL.
Hiển thị rõ điều kiện: BB mở rộng, EMA strict align, nến đúng hướng, SL/TP theo EMA10.
"""

import os
import sys
import time
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mexc_api import MexcAPI
from indicators import add_indicators
from strategy import detect_trend, detect_entry
from backtest import fetch_klines_batch, filter_weekdays, run_backtest

# ─── Load config ─────────────────────────────────────────────
_cfg = {}
if os.path.exists("config.json"):
    with open("config.json", "r", encoding="utf-8") as f:
        _cfg = json.load(f)

SYMBOL   = _cfg.get("symbol", "XAUT_USDT")
PROXY    = _cfg.get("proxy", "")
TP_F     = _cfg.get("tp_factor", 2.0)
SL_F     = _cfg.get("sl_factor", 0.5)
MIN_RR   = _cfg.get("min_rr_ratio", 1.5)

# ─── Fetch data ───────────────────────────────────────────────
print("📡 Đang lấy data...")
api = MexcAPI(proxy=PROXY)
end_ts   = int(time.time())
start_ts = end_ts - 30 * 86400  # 30 ngày

df_15m = fetch_klines_batch(api, SYMBOL, "15m", start_ts, end_ts)
df_1m  = fetch_klines_batch(api, SYMBOL, "1m",  start_ts, end_ts)

df_15m = filter_weekdays(df_15m)
df_1m  = filter_weekdays(df_1m)
print(f"✅ {len(df_1m)} nến 1m | {len(df_15m)} nến 15m")

# ─── Chạy backtest ────────────────────────────────────────────
print("🔄 Chạy backtest...")
trades, df_1m_ind, df_15m_ind = run_backtest(
    df_1m, df_15m,
    tp_factor=TP_F, sl_factor=SL_F, min_rr=MIN_RR,
    ema_fast=_cfg.get("ema_fast", 5),
    ema_mid=_cfg.get("ema_mid", 10),
    ema_slow=_cfg.get("ema_slow", 20),
    bb_period=_cfg.get("bb_period", 20),
    bb_std=_cfg.get("bb_std", 2.0),
    cooldown_bars=_cfg.get("cooldown", 60),
    min_ema_spread=_cfg.get("min_ema_spread", 0.15),
    min_adx=_cfg.get("min_adx", 20),
    use_macd_filter=_cfg.get("use_macd_filter", False),
    use_willr_filter=_cfg.get("use_willr_filter", True),
    willr_low=_cfg.get("willr_low", -85),
    willr_high=_cfg.get("willr_high", -15),
    use_atr_filter=_cfg.get("use_atr_filter", True),
    use_rsi5_filter=_cfg.get("use_rsi5_filter", True),
    rsi5_long_min=_cfg.get("rsi5_long_min", 57),
    rsi5_short_max=_cfg.get("rsi5_short_max", 45),
    min_atr_pct=_cfg.get("min_atr_pct", 0.1),
    min_confluence=_cfg.get("min_confluence", 4),
    use_stoch_filter=_cfg.get("use_stoch_filter", True),
    use_session_filter=_cfg.get("use_session_filter", True),
    skip_hours=_cfg.get("skip_hours", [3, 4, 7]),
    use_trend_exit=_cfg.get("use_trend_exit", True),
    use_hmm_regime=_cfg.get("use_hmm_regime", False),
)

# ─── Chọn 3 TP + 3 SL ───────────────────────────────────────
tp_trades = [t for t in trades if t['result'] == 'TP']
sl_trades = [t for t in trades if t['result'] == 'SL']

print(f"✅ Tìm thấy {len(tp_trades)} TP + {len(sl_trades)} SL")

if len(tp_trades) < 3 or len(sl_trades) < 3:
    print(f"❌ Cần >= 3 TP ({len(tp_trades)}) và >= 3 SL ({len(sl_trades)})!")
    sys.exit(0)

# Chọn 3 TP lãi nhiều nhất + 3 SL lỗ nhiều nhất (đa dạng)
tp_trades.sort(key=lambda t: t['pnl_pct'], reverse=True)
sl_trades.sort(key=lambda t: t['pnl_pct'])
selected = tp_trades[:3] + sl_trades[:3]
# Sắp lại theo thời gian
selected.sort(key=lambda t: t['entry_time'])
for i, t in enumerate(selected):
    t['_idx'] = i + 1

print(f"\n🎨 Vẽ 6 lệnh: 3 TP + 3 SL")

# ─── Màu sắc ─────────────────────────────────────────────────
DARK_BG   = "#0d1117"
GREEN     = "#00d084"
RED       = "#ff4747"
YELLOW    = "#f0d060"
BLUE      = "#4da6ff"
GRAY      = "#4a5568"
CANDLE_UP = "#26a69a"
CANDLE_DN = "#ef5350"
EMA5_C    = "#f59e0b"
EMA10_C   = "#8b5cf6"
EMA20_C   = "#3b82f6"
BB_C      = "#60a5fa"
ORANGE    = "#ff8c00"
CYAN      = "#00e5ff"

WINDOW_BARS = 90


def draw_trade(ax, ax_bb, df_window: pd.DataFrame, trade: dict, idx_in_window: int):
    """Vẽ nến + indicators + entry/TP/SL + BB width subplot."""
    df = df_window.reset_index(drop=True)
    n  = len(df)
    xs = np.arange(n)
    ei = idx_in_window

    # ═══════ Main Chart (ax) ═══════
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors='#9ca3af', labelsize=7)
    for spine in ax.spines.values():
        spine.set_color(GRAY)

    # ── Bollinger Bands ──
    bb_u = df['bb_upper'].values
    bb_l = df['bb_lower'].values
    bb_m = df['bb_middle'].values
    ax.fill_between(xs, bb_l, bb_u, alpha=0.08, color=BB_C, zorder=1)
    ax.plot(xs, bb_u, color=BB_C, lw=0.7, alpha=0.7, zorder=2, label='BB Upper/Lower')
    ax.plot(xs, bb_l, color=BB_C, lw=0.7, alpha=0.7, zorder=2)
    ax.plot(xs, bb_m, color=BB_C, lw=0.5, alpha=0.4, linestyle='--', zorder=2)

    # ── EMA lines ──
    ax.plot(xs, df['ema_fast'].values,  color=EMA5_C,  lw=1.1, label='EMA5',  zorder=3)
    ax.plot(xs, df['ema_mid'].values,   color=EMA10_C, lw=1.1, label='EMA10', zorder=3)
    ax.plot(xs, df['ema_slow'].values,  color=EMA20_C, lw=1.1, label='EMA20', zorder=3)

    # ── Candles ──
    for i, row in df.iterrows():
        x = i
        o, c, h, l = row['open'], row['close'], row['high'], row['low']
        color = CANDLE_UP if c >= o else CANDLE_DN
        ax.plot([x, x], [l, h], color=color, lw=0.7, zorder=4)
        body_bot = min(o, c)
        body_h   = max(abs(c - o), 0.01)
        rect = mpatches.FancyBboxPatch(
            (x - 0.35, body_bot), 0.7, body_h,
            boxstyle="square,pad=0",
            facecolor=color, edgecolor=color, lw=0, zorder=5
        )
        ax.add_patch(rect)

    # ── Entry / TP / SL ──
    entry  = trade['entry']
    tp     = trade['tp']
    sl     = trade['sl']
    result = trade['result']
    side   = trade['side']

    # Highlight cột entry
    ax.axvline(x=ei, color=YELLOW, lw=1.0, alpha=0.6, zorder=3)

    # Đường entry / TP / SL — chỉ từ nến entry tới cuối
    for y_val, clr, style, lbl in [(entry, YELLOW, '-', 'Entry'),
                                    (tp, GREEN, '--', 'TP'),
                                    (sl, RED, '--', 'SL')]:
        ax.hlines(y=y_val, xmin=ei, xmax=n - 1, colors=clr, linewidths=1.2,
                  linestyles=style, alpha=0.9, zorder=6)

    # Vùng tô màu reward/risk
    xs_after = xs[ei:]
    if side == "LONG":
        ax.fill_between(xs_after, entry, tp, alpha=0.12, color=GREEN, zorder=2)
        ax.fill_between(xs_after, sl, entry, alpha=0.12, color=RED,   zorder=2)
    else:
        ax.fill_between(xs_after, tp, entry, alpha=0.12, color=GREEN, zorder=2)
        ax.fill_between(xs_after, entry, sl, alpha=0.12, color=RED,   zorder=2)

    # Label TP/SL/Entry bên phải
    xr = n - 1
    risk_dist = abs(entry - sl)
    tp_dist   = abs(tp - entry)
    rr_val    = tp_dist / risk_dist if risk_dist > 0 else 0

    ax.annotate(f"TP {tp:.1f} (+{tp_dist:.1f})", xy=(xr, tp), fontsize=7, color=GREEN,
                ha='right', va='bottom' if side == "LONG" else 'top',
                bbox=dict(boxstyle='round,pad=0.2', fc=DARK_BG, ec=GREEN, alpha=0.85))
    ax.annotate(f"Entry {entry:.1f}", xy=(xr, entry), fontsize=7, color=YELLOW,
                ha='right', va='center',
                bbox=dict(boxstyle='round,pad=0.2', fc=DARK_BG, ec=YELLOW, alpha=0.85))
    ax.annotate(f"SL {sl:.1f} (-{risk_dist:.1f})", xy=(xr, sl), fontsize=7, color=RED,
                ha='right', va='top' if side == "LONG" else 'bottom',
                bbox=dict(boxstyle='round,pad=0.2', fc=DARK_BG, ec=RED, alpha=0.85))

    # ── EMA10 đường tham chiếu SL ──
    ema10_at_entry = df.iloc[ei]['ema_mid']
    ax.plot([ei - 2, ei + 5], [ema10_at_entry, ema10_at_entry],
            color=EMA10_C, lw=1.5, linestyle=':', alpha=0.8, zorder=7)
    ax.annotate(f"EMA10={ema10_at_entry:.1f}\n(SL ref)", xy=(ei + 5, ema10_at_entry),
                fontsize=6, color=EMA10_C, ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc=DARK_BG, ec=EMA10_C, alpha=0.7))

    # Marker entry — hình tam giác matplotlib (không phụ thuộc font)
    arrow_color = GREEN if side == "LONG" else RED
    marker_shape = '^' if side == "LONG" else 'v'
    # Tính offset dựa trên range giá trong cửa sổ
    price_range = df['high'].max() - df['low'].min()
    offset = price_range * 0.012
    marker_y = entry - offset if side == "LONG" else entry + offset
    ax.plot(ei, marker_y, marker=marker_shape, color=arrow_color,
            markersize=14, zorder=10, markeredgecolor='white',
            markeredgewidth=0.8, linestyle='None')
    # Label "LONG" / "SHORT" nhỏ dưới/trên tam giác
    label_y = marker_y - offset if side == "LONG" else marker_y + offset
    ax.annotate(side, xy=(ei, label_y), fontsize=7, color=arrow_color,
                ha='center', va='top' if side == "LONG" else 'bottom',
                fontweight='bold', zorder=11)

    # ── Annotation: điều kiện vào lệnh ──
    row_e = df.iloc[ei]
    cond_lines = []
    if side == "LONG":
        cond_lines.append(f"✓ EMA5({row_e['ema_fast']:.1f}) > EMA10({row_e['ema_mid']:.1f}) > EMA20({row_e['ema_slow']:.1f})")
        cond_lines.append(f"✓ Bullish candle (C={row_e['close']:.1f} > O={row_e['open']:.1f})")
    else:
        cond_lines.append(f"✓ EMA5({row_e['ema_fast']:.1f}) < EMA10({row_e['ema_mid']:.1f}) < EMA20({row_e['ema_slow']:.1f})")
        cond_lines.append(f"✓ Bearish candle (C={row_e['close']:.1f} < O={row_e['open']:.1f})")
    cond_lines.append(f"✓ BB expanding (width={row_e['bb_width']:.2f})")
    cond_lines.append(f"✓ SL = EMA10 ± ATR buffer | R:R = {rr_val:.1f}")
    cond_text = "\n".join(cond_lines)

    # Đặt annotation góc trên bên trái
    ax.text(0.01, 0.97, cond_text, transform=ax.transAxes,
            fontsize=6.5, color=CYAN, va='top', ha='left',
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', fc='#1a1f2e', ec=CYAN, alpha=0.85))

    # Kết quả exit
    if trade.get('exit_time'):
        exit_ts  = trade['exit_time']
        exit_idx = df.index[df['time'] == exit_ts].tolist()
        if exit_idx:
            ei2 = exit_idx[0]
            exit_price = trade.get('exit', tp if result == 'TP' else sl)
            if result == 'TP':
                ax.annotate('★ TP HIT', xy=(ei2, tp),
                            fontsize=9, color=GREEN, ha='center', va='bottom',
                            fontweight='bold', zorder=9,
                            bbox=dict(boxstyle='round,pad=0.2', fc=DARK_BG, ec=GREEN, alpha=0.8))
            else:
                ax.annotate('✕ SL HIT', xy=(ei2, sl),
                            fontsize=9, color=RED, ha='center', va='top',
                            fontweight='bold', zorder=9,
                            bbox=dict(boxstyle='round,pad=0.2', fc=DARK_BG, ec=RED, alpha=0.8))

    # Title
    entry_dt = datetime.fromtimestamp(trade['entry_time']).strftime('%m/%d %H:%M')
    pnl_str  = f"{trade['pnl_pct']:+.3f}%"
    res_str  = '✅ TP' if result == 'TP' else '❌ SL'
    title = f"#{trade.get('_idx','?')} {side} | {entry_dt} | {res_str} {pnl_str} | R:R={rr_val:.1f} | {trade.get('reason','')[:50]}"
    ax.set_title(title, fontsize=8, color='#e5e7eb', loc='left', pad=4,
                 fontweight='bold')

    # X ticks
    tick_positions = list(range(0, n, max(1, n // 10)))
    tick_labels    = []
    for tp_ in tick_positions:
        if tp_ < len(df):
            ts_ = df.iloc[tp_]['time']
            tick_labels.append(datetime.fromtimestamp(ts_).strftime('%H:%M'))
        else:
            tick_labels.append('')
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=6, color='#9ca3af')
    ax.set_xlim(-1, n)

    # ═══════ BB Width subplot (ax_bb) ═══════
    ax_bb.set_facecolor(DARK_BG)
    ax_bb.tick_params(colors='#9ca3af', labelsize=6)
    for spine in ax_bb.spines.values():
        spine.set_color(GRAY)

    bb_widths = df['bb_width'].values
    # Tô màu: expanding = xanh, contracting = đỏ
    colors_bb = []
    for j in range(len(bb_widths)):
        if j > 0 and bb_widths[j] > bb_widths[j - 1]:
            colors_bb.append(GREEN)
        elif j > 0:
            colors_bb.append('#ff6b6b')
        else:
            colors_bb.append(GRAY)
    ax_bb.bar(xs, bb_widths, color=colors_bb, alpha=0.7, width=0.8)
    ax_bb.axvline(x=ei, color=YELLOW, lw=1.0, alpha=0.6)
    ax_bb.set_ylabel('BB Width', fontsize=6, color='#9ca3af')
    ax_bb.set_xlim(-1, n)
    ax_bb.set_xticks([])

    # Label "EXPANDING" tại entry
    ax_bb.annotate('▲ EXPANDING', xy=(ei, bb_widths[ei]), fontsize=6.5,
                   color=GREEN, ha='center', va='bottom', fontweight='bold')


# ─── Vẽ từng lệnh trong figure riêng ────────────────────────
ts_array = df_1m_ind['time'].values
ts_dict  = {int(ts): i for i, ts in enumerate(ts_array)}

legend_elements = [
    Line2D([0], [0], color=EMA5_C,  label='EMA5',   lw=1.2),
    Line2D([0], [0], color=EMA10_C, label='EMA10',  lw=1.2),
    Line2D([0], [0], color=EMA20_C, label='EMA20',  lw=1.2),
    Line2D([0], [0], color=BB_C,    label='BB(20,2)', lw=1.2),
    Line2D([0], [0], color=YELLOW,  label='Entry',  lw=1.2),
    Line2D([0], [0], color=GREEN,   label='TP',     lw=1.2, linestyle='--'),
    Line2D([0], [0], color=RED,     label='SL',     lw=1.2, linestyle='--'),
    Line2D([0], [0], color=EMA10_C, label='EMA10 (SL ref)', lw=1.2, linestyle=':'),
]

figures = []

for plot_i, trade in enumerate(selected):
    entry_ts  = int(trade['entry_time'])
    entry_pos = ts_dict.get(entry_ts, None)
    if entry_pos is None:
        diffs = np.abs(ts_array - entry_ts)
        entry_pos = int(np.argmin(diffs))

    pre_bars  = 25
    post_bars = WINDOW_BARS - pre_bars
    win_start = max(0, entry_pos - pre_bars)
    win_end   = min(len(df_1m_ind), entry_pos + post_bars)
    df_win    = df_1m_ind.iloc[win_start:win_end].copy()
    idx_in_win = entry_pos - win_start

    # Mỗi lệnh 1 figure riêng
    fig = plt.figure(figsize=(20, 7), facecolor=DARK_BG, num=plot_i + 1)
    res_emoji = '✅ TP' if trade['result'] == 'TP' else '❌ SL'
    fig.suptitle(
        f"Lệnh #{trade.get('_idx','?')} — XAUT/USDT 1m | BB Expanding + EMA Strict + EMA10 SL/TP | {res_emoji}",
        color='#e5e7eb', fontsize=12, fontweight='bold'
    )

    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.15, height_ratios=[4, 1])
    ax    = fig.add_subplot(gs[0])
    ax_bb = fig.add_subplot(gs[1])

    draw_trade(ax, ax_bb, df_win, trade, idx_in_win)

    ax.legend(handles=legend_elements, loc='upper right', fontsize=6.5,
              facecolor='#1f2937', edgecolor=GRAY, labelcolor='#d1d5db', ncol=4)

    plt.tight_layout(pad=1.2)
    figures.append(fig)

# ─── Summary ─────────────────────────────────────────────────
wins = sum(1 for t in selected if t['result'] == 'TP')
losses = sum(1 for t in selected if t['result'] == 'SL')
total_pnl = sum(t['pnl_pct'] for t in selected)
print(f"\n📊 Demo: {wins} TP + {losses} SL | PnL={total_pnl:+.2f}%")
print("   6 cửa sổ riêng biệt — đóng tất cả để thoát.")

plt.show()
