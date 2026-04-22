"""
Vẽ chart nến 1m cho 3 lệnh THẮNG + 3 lệnh THUA tiêu biểu.
Dùng cache data (không cần API). Hiển thị Entry, TP, SL, BB, EMA.
"""
import os, sys, json
import numpy as np
import pandas as pd
from datetime import datetime

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators
from backtest import run_backtest, filter_weekdays

# ─── Config ───────────────────────────────────────────────────
with open("config.json", "r", encoding="utf-8") as f:
    cfg = json.load(f)

# ─── Load cached data ────────────────────────────────────────
print("📦 Loading cached data...")
df1 = pd.read_csv("cache_data/XAUT_USDT_1m.csv")
df15 = pd.read_csv("cache_data/XAUT_USDT_15m.csv")
for df in [df1, df15]:
    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
df1 = filter_weekdays(df1)
df15 = filter_weekdays(df15)
print(f"   1m: {len(df1)} nến | 15m: {len(df15)} nến")

# ─── Run backtest ─────────────────────────────────────────────
print("🔄 Chạy backtest...")
trades, df1i, df15i = run_backtest(
    df1, df15,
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
    use_macd_filter=cfg.get("use_macd_filter", False),
    use_willr_filter=cfg.get("use_willr_filter", True),
    willr_low=cfg.get("willr_low", -85),
    willr_high=cfg.get("willr_high", -15),
    use_atr_filter=cfg.get("use_atr_filter", True),
    use_rsi5_filter=cfg.get("use_rsi5_filter", True),
    rsi5_long_min=cfg.get("rsi5_long_min", 57),
    rsi5_short_max=cfg.get("rsi5_short_max", 45),
    min_atr_pct=cfg.get("min_atr_pct", 0.10),
    min_confluence=cfg.get("min_confluence", 4),
    use_stoch_filter=cfg.get("use_stoch_filter", True),
    use_session_filter=cfg.get("use_session_filter", True),
    skip_hours=cfg.get("skip_hours", [3, 4, 7]),
    use_trend_exit=cfg.get("use_trend_exit", True),
    use_hmm_regime=cfg.get("use_hmm_regime", False),
)

# ─── Chọn 3 WIN + 3 LOSE tiêu biểu ─────────────────────────
wins = sorted([t for t in trades if t['result'] in ('TP', 'HALF_TP')],
              key=lambda x: x['pnl_pct'], reverse=True)
losses = sorted([t for t in trades if t['result'] == 'SL'],
                key=lambda x: x['pnl_pct'])

selected = []
# 3 lệnh thắng lớn nhất
for t in wins[:3]:
    t['_tag'] = '✅ WIN'
    selected.append(t)
# 3 lệnh thua lớn nhất
for t in losses[:3]:
    t['_tag'] = '❌ LOSE'
    selected.append(t)

for i, t in enumerate(selected):
    t['_idx'] = i + 1

print(f"\n🎨 Vẽ {len(selected)} lệnh: 3 WIN + 3 LOSE\n")

# ─── Colors ───────────────────────────────────────────────────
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

WINDOW_BARS = 80   # nến hiển thị quanh mỗi lệnh

# ─── Time lookup ──────────────────────────────────────────────
ts_array = df1i['time'].values
ts_dict  = {int(ts): i for i, ts in enumerate(ts_array)}


def draw_trade(ax, df_window, trade, idx_in_window):
    """Vẽ nến + BB + EMA + entry/TP/SL."""
    df = df_window.reset_index(drop=True)
    n = len(df)
    xs = np.arange(n)

    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors='#9ca3af', labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRAY)

    # ── BB ──
    ax.fill_between(xs, df['bb_lower'], df['bb_upper'], alpha=0.08, color=BB_C, zorder=1)
    ax.plot(xs, df['bb_upper'], color=BB_C, lw=1.0, alpha=0.6, zorder=2)
    ax.plot(xs, df['bb_lower'], color=BB_C, lw=1.0, alpha=0.6, zorder=2)
    ax.plot(xs, df['bb_middle'], color=BB_C, lw=0.8, alpha=0.4, linestyle='--', zorder=2)

    # ── EMA ──
    ax.plot(xs, df['ema_fast'], color=EMA5_C, lw=1.3, zorder=3)
    ax.plot(xs, df['ema_mid'], color=EMA10_C, lw=1.3, zorder=3)
    ax.plot(xs, df['ema_slow'], color=EMA20_C, lw=1.3, zorder=3)

    # ── Candles ──
    for i, row in df.iterrows():
        o, c, h, l = row['open'], row['close'], row['high'], row['low']
        color = CANDLE_UP if c >= o else CANDLE_DN
        ax.plot([i, i], [l, h], color=color, lw=1.2, zorder=4)
        body_bot = min(o, c)
        body_h = max(abs(c - o), 0.01)
        rect = mpatches.FancyBboxPatch(
            (i - 0.4, body_bot), 0.8, body_h,
            boxstyle="square,pad=0", facecolor=color, edgecolor=color, lw=0, zorder=5
        )
        ax.add_patch(rect)

    entry = trade['entry']
    tp = trade['tp']
    sl = trade['sl']
    side = trade['side']
    result = trade['result']
    ei = idx_in_window

    # ── Entry vertical ──
    ax.axvline(x=ei, color=YELLOW, lw=1.2, alpha=0.5, zorder=3)

    # ── TP / SL / Entry lines ──
    ax.axhline(y=entry, color=YELLOW, lw=1.8, linestyle='-', alpha=0.9, zorder=6)
    ax.axhline(y=tp, color=GREEN, lw=1.5, linestyle='--', alpha=0.9, zorder=6)
    ax.axhline(y=sl, color=RED, lw=1.5, linestyle='--', alpha=0.9, zorder=6)

    # ── Fill reward / risk zones ──
    xs_after = xs[ei:]
    if side == "LONG":
        ax.fill_between(xs_after, entry, tp, alpha=0.12, color=GREEN, zorder=2)
        ax.fill_between(xs_after, sl, entry, alpha=0.12, color=RED, zorder=2)
    else:
        ax.fill_between(xs_after, tp, entry, alpha=0.12, color=GREEN, zorder=2)
        ax.fill_between(xs_after, entry, sl, alpha=0.12, color=RED, zorder=2)

    # ── Labels ──
    xr = n - 1
    ax.annotate(f"TP {tp:.1f}", xy=(xr, tp), fontsize=10, color=GREEN, ha='right', va='center',
                bbox=dict(boxstyle='round,pad=0.3', fc=DARK_BG, ec=GREEN, alpha=0.85, lw=1.5))
    ax.annotate(f"Entry {entry:.1f}", xy=(xr, entry), fontsize=10, color=YELLOW, ha='right', va='center',
                bbox=dict(boxstyle='round,pad=0.3', fc=DARK_BG, ec=YELLOW, alpha=0.85, lw=1.5))
    ax.annotate(f"SL {sl:.1f}", xy=(xr, sl), fontsize=10, color=RED, ha='right', va='center',
                bbox=dict(boxstyle='round,pad=0.3', fc=DARK_BG, ec=RED, alpha=0.85, lw=1.5))

    # ── Entry arrow ──
    marker = '▲' if side == "LONG" else '▼'
    arrow_color = GREEN if side == "LONG" else RED
    ax.annotate(marker, xy=(ei, entry), fontsize=14, color=arrow_color,
                ha='center', va='center', zorder=8,
                bbox=dict(boxstyle='round,pad=0.2', fc=DARK_BG, ec=arrow_color, alpha=0.9, lw=1.5))

    # ── Exit marker ──
    if trade.get('exit_time'):
        exit_ts = int(trade['exit_time'])
        exit_idxs = df.index[df['time'].astype(int) == exit_ts].tolist()
        if exit_idxs:
            ei2 = exit_idxs[0]
            if result in ('TP', 'HALF_TP'):
                ax.annotate('★', xy=(ei2, tp), fontsize=16, color=GREEN,
                            ha='center', va='center', fontweight='bold', zorder=9)
            elif result == 'SL':
                ax.annotate('✕', xy=(ei2, sl), fontsize=16, color=RED,
                            ha='center', va='center', fontweight='bold', zorder=9)

    # ── PnL annotation at entry ──
    pnl = trade['pnl_pct']
    pnl_color = GREEN if pnl > 0 else RED
    ax.annotate(f"{pnl:+.3f}%", xy=(ei, entry),
                xytext=(ei + 3, entry + (tp - entry) * 0.3 if side == 'LONG' else entry - (entry - tp) * 0.3),
                fontsize=11, color=pnl_color, fontweight='bold', zorder=9,
                arrowprops=dict(arrowstyle='->', color=pnl_color, lw=1.2))

    # ── Title ──
    entry_dt = datetime.fromtimestamp(trade['entry_time']).strftime('%m/%d %H:%M')
    duration = trade.get('duration', 0)
    rr_val = abs(tp - entry) / abs(sl - entry) if abs(sl - entry) > 0 else 0
    res_icon = 'TP' if result == 'TP' else ('HALF_TP' if result == 'HALF_TP' else 'SL')
    res_sym = 'WIN' if pnl > 0 else 'LOSE'
    title = (f"#{trade['_idx']} {res_sym}  |  {side}  |  {entry_dt}  |  "
             f"{res_icon}  {pnl:+.3f}%  |  RR={rr_val:.1f}  |  {duration:.0f}m  |  "
             f"{trade.get('reason', '')[:60]}")
    ax.set_title(title, fontsize=10, color='#e5e7eb', loc='left', pad=6)

    # ── X ticks ──
    step = max(1, n // 10)
    ticks = list(range(0, n, step))
    labels = []
    for t in ticks:
        if t < len(df):
            labels.append(datetime.fromtimestamp(df.iloc[t]['time']).strftime('%H:%M'))
        else:
            labels.append('')
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=8, color='#9ca3af')
    ax.set_xlim(-1, n)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0f}'))
    ax.tick_params(axis='y', labelsize=9)


# ─── Stats ────────────────────────────────────────────────────
total_pnl = sum(t['pnl_pct'] for t in trades if t['result'] in ('TP', 'SL', 'HALF_TP'))
total_trades = len([t for t in trades if t['result'] in ('TP', 'SL', 'HALF_TP')])
total_wins = len([t for t in trades if t['result'] in ('TP', 'HALF_TP')])
wr = total_wins / total_trades * 100 if total_trades > 0 else 0

legend_elements = [
    Line2D([0], [0], color=EMA5_C,  label='EMA5',  lw=1.5),
    Line2D([0], [0], color=EMA10_C, label='EMA10', lw=1.5),
    Line2D([0], [0], color=EMA20_C, label='EMA20', lw=1.5),
    Line2D([0], [0], color=BB_C,    label='BB(20,2)', lw=1.5),
    Line2D([0], [0], color=YELLOW,  label='Entry',  lw=1.5),
    Line2D([0], [0], color=GREEN,   label='TP',     lw=1.5, linestyle='--'),
    Line2D([0], [0], color=RED,     label='SL',     lw=1.5, linestyle='--'),
]

# ─── Vẽ từng lệnh trên 1 cửa sổ riêng ───────────────────────
current_idx = [0]  # mutable for closure

def show_trade(idx):
    """Vẽ 1 lệnh lên figure."""
    trade = selected[idx]
    fig.clf()
    ax = fig.add_subplot(111)

    entry_ts = int(trade['entry_time'])
    entry_pos = ts_dict.get(entry_ts, None)
    if entry_pos is None:
        diffs = np.abs(ts_array - entry_ts)
        entry_pos = int(np.argmin(diffs))

    pre = 25
    post = WINDOW_BARS - pre
    win_start = max(0, entry_pos - pre)
    win_end = min(len(df1i), entry_pos + post)
    df_win = df1i.iloc[win_start:win_end].copy()
    idx_in_win = entry_pos - win_start

    draw_trade(ax, df_win, trade, idx_in_win)
    ax.legend(handles=legend_elements, loc='upper left', fontsize=11,
              facecolor='#1f2937', edgecolor=GRAY, labelcolor='#d1d5db', ncol=7)

    fig.suptitle(
        f"XAUT/USDT  |  {total_trades} trades  WR={wr:.1f}%  PnL={total_pnl:+.2f}%  |  "
        f"Lenh {idx+1}/{len(selected)}  |  [<-] [->] de chuyen  |  [Q] thoat",
        color='#e5e7eb', fontsize=13, fontweight='bold', y=0.98
    )
    fig.canvas.draw()

def on_key(event):
    """Xử lý phím mũi tên để chuyển lệnh."""
    if event.key == 'right' or event.key == 'down':
        current_idx[0] = min(current_idx[0] + 1, len(selected) - 1)
        show_trade(current_idx[0])
    elif event.key == 'left' or event.key == 'up':
        current_idx[0] = max(current_idx[0] - 1, 0)
        show_trade(current_idx[0])
    elif event.key == 'q':
        plt.close(fig)

fig = plt.figure(figsize=(24, 10), facecolor=DARK_BG)
fig.canvas.mpl_connect('key_press_event', on_key)

show_trade(0)

# ─── Summary ──────────────────────────────────────────────────
print("📊 Chi tiết 6 lệnh:")
for t in selected:
    dt = datetime.fromtimestamp(t['entry_time']).strftime('%m/%d %H:%M')
    print(f"   #{t['_idx']} {t['_tag']:8s} {t['side']:5s} {dt} Entry={t['entry']:.1f} "
          f"TP={t['tp']:.1f} SL={t['sl']:.1f} PnL={t['pnl_pct']:+.3f}% {t.get('duration',0):.0f}m")

print("\n   [<-] [->] de chuyen lenh  |  [Q] thoat")
plt.show()
