"""
Phân tích hành vi nến 1m + 15m SAU KHI VÀO LỆNH
→ Tìm điều kiện cắt lệnh sớm (early exit) để giảm loss

Phân tích:
1. 15m: Trend đảo chiều? ADX giảm? EMA cross ngược?
2. 1m: EMA cross ngược? RSI/Stoch diverge? BB position? 
3. So sánh WIN vs LOSS → tìm pattern khác biệt rõ nhất
"""

import sys, os
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import load_cache, run_backtest, filter_weekdays
from indicators import add_indicators
from strategy import detect_trend

# ═══════════════════════════════════════════════════════════════
#  LOAD DATA + RUN BACKTEST
# ═══════════════════════════════════════════════════════════════

print("Loading data...")
df_1m = load_cache("XAUT_USDT", "1m")
df_15m = load_cache("XAUT_USDT", "15m")
df_1m = filter_weekdays(df_1m)
df_15m = filter_weekdays(df_15m)

print("Running backtest...")
trades, _, _ = run_backtest(
    df_1m, df_15m,
    tp_factor=1.0, sl_factor=0.5, min_rr=1.5,
    ema_fast=5, ema_mid=10, ema_slow=20,
    bb_period=20, bb_std=2.0, cooldown_bars=60,
    min_ema_spread=0.15,
    min_adx=20,
    use_macd_filter=False, use_willr_filter=True,
    willr_low=-85, willr_high=-15,
    use_atr_filter=True, use_rsi5_filter=True,
    rsi5_long_min=57, rsi5_short_max=45,
    min_atr_pct=0.10,
    min_confluence=4, use_stoch_filter=True,
    use_session_filter=True, skip_hours=[3, 4, 7]
)

# Compute indicators
print("Computing indicators...")
df_1m_ind = add_indicators(df_1m, 5, 10, 20, 20, 2.0)
df_15m_ind = add_indicators(df_15m, 5, 10, 20, 20, 2.0)

# Pre-compute 15m trend
trend_cache = {}
for i in range(21, len(df_15m_ind)):
    window = df_15m_ind.iloc[:i + 1]
    trend = detect_trend(window, min_ema_spread=0.15, min_adx=20)
    trend_cache[df_15m_ind.iloc[i]['time']] = trend

times_15m_sorted = sorted(trend_cache.keys())

def get_trend_at(ts):
    idx = np.searchsorted(times_15m_sorted, ts, side='right') - 1
    if idx < 0:
        return "NEUTRAL"
    return trend_cache[times_15m_sorted[idx]]

def get_15m_bar_at(ts):
    """Get 15m bar at or before timestamp ts."""
    idx = np.searchsorted(df_15m_ind['time'].values, ts, side='right') - 1
    if idx < 0:
        return None
    return df_15m_ind.iloc[idx]

# Create time-indexed lookup for 1m
df_1m_ind = df_1m_ind.set_index('time')
df_1m_ind = df_1m_ind[~df_1m_ind.index.duplicated(keep='last')]

# ═══════════════════════════════════════════════════════════════
#  PHÂN TÍCH TỪNG TRADE: hành vi sau entry
# ═══════════════════════════════════════════════════════════════

print(f"\nPhân tích {len(trades)} trades...\n")

analysis_data = []

for t in trades:
    entry_ts = t['entry_time']
    exit_ts = t['exit_time']
    side = t['side']
    entry_price = t['entry']
    result = t['result']
    pnl = t['pnl_pct']
    is_win = result in ['TP', 'HALF_TP']
    
    # Get 1m bars after entry
    mask = (df_1m_ind.index > entry_ts) & (df_1m_ind.index <= exit_ts)
    bars_after = df_1m_ind[mask]
    
    if len(bars_after) < 2:
        continue
    
    # --- 15M ANALYSIS ---
    # 15m trend at entry
    trend_at_entry = get_trend_at(entry_ts)
    
    # 15m trend changes during trade
    trend_reversed = False
    trend_neutral = False
    bars_to_trend_change = None
    
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        trend_now = get_trend_at(ts)
        expected = "BULLISH" if side == "LONG" else "BEARISH"
        if trend_now != expected and bars_to_trend_change is None:
            bars_to_trend_change = bar_idx + 1
            if trend_now == "NEUTRAL":
                trend_neutral = True
            else:
                trend_reversed = True
    
    # 15m ADX at entry vs during trade
    bar_15m_entry = get_15m_bar_at(entry_ts)
    bar_15m_exit = get_15m_bar_at(exit_ts)
    adx_entry = bar_15m_entry['adx'] if bar_15m_entry is not None and pd.notna(bar_15m_entry.get('adx')) else None
    adx_exit = bar_15m_exit['adx'] if bar_15m_exit is not None and pd.notna(bar_15m_exit.get('adx')) else None
    adx_drop = (adx_entry - adx_exit) if adx_entry and adx_exit else None
    
    # 15m EMA spread at entry vs exit
    if bar_15m_entry is not None:
        ema_spread_15m_entry = abs(bar_15m_entry['ema_fast'] - bar_15m_entry['ema_slow'])
    else:
        ema_spread_15m_entry = None
    if bar_15m_exit is not None:
        ema_spread_15m_exit = abs(bar_15m_exit['ema_fast'] - bar_15m_exit['ema_slow'])
    else:
        ema_spread_15m_exit = None
    
    # --- 1M ANALYSIS ---
    # EMA cross against position within N bars
    ema_cross_against = None
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        if pd.isna(bar['ema_fast']) or pd.isna(bar['ema_mid']):
            continue
        if side == "LONG" and bar['ema_fast'] < bar['ema_mid']:
            ema_cross_against = bar_idx + 1
            break
        elif side == "SHORT" and bar['ema_fast'] > bar['ema_mid']:
            ema_cross_against = bar_idx + 1
            break
    
    # Price closes below/above EMA slow (1m) — counter-trend sign
    price_vs_ema_slow = None
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        if pd.isna(bar['ema_slow']):
            continue
        if side == "LONG" and bar['close'] < bar['ema_slow']:
            price_vs_ema_slow = bar_idx + 1
            break
        elif side == "SHORT" and bar['close'] > bar['ema_slow']:
            price_vs_ema_slow = bar_idx + 1
            break
    
    # RSI5 divergence: enters overbought/oversold against position
    rsi5_diverge = None
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        rsi5 = bar.get('rsi5', float('nan'))
        if pd.isna(rsi5):
            continue
        if side == "LONG" and rsi5 < 40:
            rsi5_diverge = bar_idx + 1
            break
        elif side == "SHORT" and rsi5 > 60:
            rsi5_diverge = bar_idx + 1
            break
    
    # Stoch K/D crosses against position
    stoch_cross_against = None
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        sk = bar.get('stoch_k', float('nan'))
        sd = bar.get('stoch_d', float('nan'))
        if pd.isna(sk) or pd.isna(sd):
            continue
        if side == "LONG" and sk < sd:
            stoch_cross_against = bar_idx + 1
            break
        elif side == "SHORT" and sk > sd:
            stoch_cross_against = bar_idx + 1
            break
    
    # Max adverse excursion within first 5, 10, 15 bars
    mae_5 = mae_10 = mae_15 = 0
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        if side == "LONG":
            adverse = (entry_price - bar['low']) / entry_price * 100
        else:
            adverse = (bar['high'] - entry_price) / entry_price * 100
        adverse = max(adverse, 0)
        if bar_idx < 5:
            mae_5 = max(mae_5, adverse)
        if bar_idx < 10:
            mae_10 = max(mae_10, adverse)
        if bar_idx < 15:
            mae_15 = max(mae_15, adverse)
    
    # Max favorable excursion within first 5 bars
    mfe_5 = 0
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        if bar_idx >= 5:
            break
        if side == "LONG":
            fav = (bar['high'] - entry_price) / entry_price * 100
        else:
            fav = (entry_price - bar['low']) / entry_price * 100
        fav = max(fav, 0)
        mfe_5 = max(mfe_5, fav)
    
    # BB position at time of exit
    last_bar = bars_after.iloc[-1]
    bb_range_exit = last_bar['bb_upper'] - last_bar['bb_lower'] if pd.notna(last_bar['bb_upper']) else 0
    bb_pos_exit = (last_bar['close'] - last_bar['bb_lower']) / bb_range_exit if bb_range_exit > 0 else 0.5
    
    # Count consecutive negative bars after entry
    consec_negative = 0
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        if side == "LONG" and bar['close'] < bar['open']:
            consec_negative += 1
        elif side == "SHORT" and bar['close'] > bar['open']:
            consec_negative += 1
        else:
            break
    
    # WillR enters extreme zone against position
    willr_extreme = None
    for bar_idx, (ts, bar) in enumerate(bars_after.iterrows()):
        willr = bar.get('willr', float('nan'))
        if pd.isna(willr):
            continue
        if side == "LONG" and willr < -85:
            willr_extreme = bar_idx + 1
            break
        elif side == "SHORT" and willr > -15:
            willr_extreme = bar_idx + 1
            break
    
    duration_bars = len(bars_after)
    
    analysis_data.append({
        'side': side,
        'result': result,
        'is_win': is_win,
        'pnl': pnl,
        'duration_bars': duration_bars,
        'trend_at_entry': trend_at_entry,
        'trend_reversed': trend_reversed,
        'trend_neutral': trend_neutral,
        'bars_to_trend_change': bars_to_trend_change,
        'adx_entry': adx_entry,
        'adx_exit': adx_exit,
        'adx_drop': adx_drop,
        'ema_spread_15m_entry': ema_spread_15m_entry,
        'ema_spread_15m_exit': ema_spread_15m_exit,
        'ema_cross_against_1m': ema_cross_against,
        'price_below_ema_slow_1m': price_vs_ema_slow,
        'rsi5_diverge_bar': rsi5_diverge,
        'stoch_cross_against_bar': stoch_cross_against,
        'willr_extreme_bar': willr_extreme,
        'mae_5': mae_5,
        'mae_10': mae_10,
        'mae_15': mae_15,
        'mfe_5': mfe_5,
        'consec_negative_start': consec_negative,
        'bb_pos_exit': bb_pos_exit,
    })

df = pd.DataFrame(analysis_data)
wins = df[df['is_win'] == True]
losses = df[df['is_win'] == False]

print(f"Tổng: {len(df)} trades | WIN: {len(wins)} | LOSS: {len(losses)}")
print()

# ═══════════════════════════════════════════════════════════════
#  BÁO CÁO
# ═══════════════════════════════════════════════════════════════

def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

# --- 1. 15M TREND CHANGE ---
section("1. TREND 15M ĐỔI CHIỀU SAU KHI VÀO LỆNH")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    n = len(subset)
    reversed_count = subset['trend_reversed'].sum()
    neutral_count = subset['trend_neutral'].sum()
    changed = reversed_count + neutral_count
    avg_bars = subset.loc[subset['bars_to_trend_change'].notna(), 'bars_to_trend_change'].mean()
    print(f"  {label:4s}: {changed}/{n} ({changed/n*100:.1f}%) trend 15m thay đổi | "
          f"Đảo: {reversed_count} | Neutral: {neutral_count} | "
          f"Trung bình sau: {avg_bars:.0f} nến 1m" if pd.notna(avg_bars) else 
          f"  {label:4s}: {changed}/{n} ({changed/n*100:.1f}%) trend 15m thay đổi")

print()
print("  → Nếu trend 15m đảo chiều hoặc NEUTRAL trong trade → nên cắt?")

# Estimate: trades where 15m trend changed - how many were losses?
changed_trades = df[df['bars_to_trend_change'].notna()]
if len(changed_trades) > 0:
    changed_loss_rate = (changed_trades['is_win'] == False).sum() / len(changed_trades) * 100
    print(f"  → Trades có trend đổi: {len(changed_trades)} | Loss rate: {changed_loss_rate:.1f}%")


# --- 2. ADX DROP ---
section("2. ADX 15M GIẢM SAU KHI VÀO LỆNH")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    valid = subset[subset['adx_drop'].notna()]
    avg_drop = valid['adx_drop'].mean() if len(valid) > 0 else 0
    big_drop = (valid['adx_drop'] > 5).sum() if len(valid) > 0 else 0
    print(f"  {label:4s}: ADX giảm TB: {avg_drop:.2f} | ADX giảm >5: {big_drop}/{len(valid)}")

# Trades with ADX drop > 5 — loss rate? 
big_adx_drop = df[(df['adx_drop'].notna()) & (df['adx_drop'] > 5)]
if len(big_adx_drop) > 0:
    loss_rate = (big_adx_drop['is_win'] == False).sum() / len(big_adx_drop) * 100
    print(f"  → Trades ADX giảm >5: {len(big_adx_drop)} | Loss rate: {loss_rate:.1f}%")


# --- 3. 1M EMA CROSS AGAINST ---
section("3. EMA 1M CROSS NGƯỢC CHIỀU (EMA5 < EMA10 cho LONG)")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    valid = subset[subset['ema_cross_against_1m'].notna()]
    avg_bar = valid['ema_cross_against_1m'].mean() if len(valid) > 0 else float('nan')
    pct = len(valid) / len(subset) * 100
    print(f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) có EMA cross ngược | "
          f"Trung bình sau: {avg_bar:.1f} nến" if pd.notna(avg_bar) else 
          f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) có EMA cross ngược")


# --- 4. PRICE BELOW EMA SLOW 1M ---
section("4. GIÁ ĐÓNG DƯỚI EMA20 (1M) — dấu hiệu yếu")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    valid = subset[subset['price_below_ema_slow_1m'].notna()]
    avg_bar = valid['price_below_ema_slow_1m'].mean() if len(valid) > 0 else float('nan')
    pct = len(valid) / len(subset) * 100
    print(f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) giá qua EMA20 ngược | "
          f"Trung bình sau: {avg_bar:.1f} nến" if pd.notna(avg_bar) else 
          f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) giá qua EMA20 ngược")


# --- 5. STOCH K/D CROSS AGAINST ---
section("5. STOCH K/D CROSS NGƯỢC CHIỀU SAU ENTRY")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    valid = subset[subset['stoch_cross_against_bar'].notna()]
    avg_bar = valid['stoch_cross_against_bar'].mean() if len(valid) > 0 else float('nan')
    pct = len(valid) / len(subset) * 100
    print(f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) Stoch cross ngược | "
          f"Trung bình sau: {avg_bar:.1f} nến" if pd.notna(avg_bar) else 
          f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) Stoch cross ngược")


# --- 6. RSI5 DIVERGE ---
section("6. RSI5 VÀO VÙNG NGƯỢC (LONG: RSI5<40, SHORT: RSI5>60)")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    valid = subset[subset['rsi5_diverge_bar'].notna()]
    avg_bar = valid['rsi5_diverge_bar'].mean() if len(valid) > 0 else float('nan')
    pct = len(valid) / len(subset) * 100
    print(f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) RSI5 diverge | "
          f"Trung bình sau: {avg_bar:.1f} nến" if pd.notna(avg_bar) else 
          f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) RSI5 diverge")


# --- 7. WILLIAMS %R EXTREME ---
section("7. WILLIAMS %R VÀO VÙNG CỰC ĐOAN NGƯỢC (LONG: <-85, SHORT: >-15)")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    valid = subset[subset['willr_extreme_bar'].notna()]
    avg_bar = valid['willr_extreme_bar'].mean() if len(valid) > 0 else float('nan')
    pct = len(valid) / len(subset) * 100
    print(f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) WillR extreme | "
          f"Trung bình sau: {avg_bar:.1f} nến" if pd.notna(avg_bar) else 
          f"  {label:4s}: {len(valid)}/{len(subset)} ({pct:.0f}%) WillR extreme")


# --- 8. CONSECUTIVE NEGATIVE CANDLES AT START ---
section("8. SỐ NẾN NGƯỢC LIÊN TIẾP NGAY SAU KHI VÀO LỆNH")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    avg_neg = subset['consec_negative_start'].mean()
    n3plus = (subset['consec_negative_start'] >= 3).sum()
    pct = n3plus / len(subset) * 100
    print(f"  {label:4s}: TB nến ngược đầu: {avg_neg:.1f} | ≥3 nến ngược: {n3plus}/{len(subset)} ({pct:.0f}%)")

# ≥3 consecutive negative — loss rate?
neg3 = df[df['consec_negative_start'] >= 3]
if len(neg3) > 0:
    loss_rate = (neg3['is_win'] == False).sum() / len(neg3) * 100
    print(f"  → Trades có ≥3 nến ngược đầu: {len(neg3)} | Loss rate: {loss_rate:.1f}%")


# --- 9. MAX ADVERSE EXCURSION ---
section("9. MAX ADVERSE EXCURSION (MDD trong trade)")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    print(f"  {label:4s}: MAE 5 bar: {subset['mae_5'].mean():.4f}% | "
          f"MAE 10 bar: {subset['mae_10'].mean():.4f}% | "
          f"MAE 15 bar: {subset['mae_15'].mean():.4f}%")

# MAE > some threshold at bar 5 → loss rate?
for threshold in [0.03, 0.05, 0.08, 0.10]:
    high_mae = df[df['mae_5'] > threshold]
    if len(high_mae) > 0:
        loss_rate = (high_mae['is_win'] == False).sum() / len(high_mae) * 100
        print(f"  → MAE 5bar > {threshold:.2f}%: {len(high_mae)} trades | Loss: {loss_rate:.0f}%")


# --- 10. DURATION ---
section("10. THỜI GIAN TRADE (số nến 1m)")

for label, subset in [("WIN", wins), ("LOSS", losses)]:
    print(f"  {label:4s}: TB: {subset['duration_bars'].mean():.0f} nến | "
          f"Median: {subset['duration_bars'].median():.0f} | "
          f"Min: {subset['duration_bars'].min():.0f} | "
          f"Max: {subset['duration_bars'].max():.0f}")


# --- 11. EARLY EXIT SIGNAL COMBINATIONS ---
section("11. KẾT HỢP TÍN HIỆU CẮT LỆNH SỚM")

print("\n  Combo: EMA cross ngược 1m + Stoch cross ngược (trong 10 nến đầu)")
early_ema_stoch = df[
    (df['ema_cross_against_1m'].notna()) & (df['ema_cross_against_1m'] <= 10) &
    (df['stoch_cross_against_bar'].notna()) & (df['stoch_cross_against_bar'] <= 10)
]
if len(early_ema_stoch) > 0:
    loss_rate = (early_ema_stoch['is_win'] == False).sum() / len(early_ema_stoch) * 100
    print(f"  → {len(early_ema_stoch)} trades | Loss rate: {loss_rate:.1f}%")
    print(f"     Win: {(early_ema_stoch['is_win']==True).sum()} | Loss: {(early_ema_stoch['is_win']==False).sum()}")

print("\n  Combo: Stoch cross ngược + RSI5 diverge (trong 10 nến đầu)")
early_stoch_rsi = df[
    (df['stoch_cross_against_bar'].notna()) & (df['stoch_cross_against_bar'] <= 10) &
    (df['rsi5_diverge_bar'].notna()) & (df['rsi5_diverge_bar'] <= 10)
]
if len(early_stoch_rsi) > 0:
    loss_rate = (early_stoch_rsi['is_win'] == False).sum() / len(early_stoch_rsi) * 100
    print(f"  → {len(early_stoch_rsi)} trades | Loss rate: {loss_rate:.1f}%")

print("\n  Combo: ≥3 nến ngược đầu + EMA cross ngược ≤5 bar")
neg3_ema = df[
    (df['consec_negative_start'] >= 3) &
    (df['ema_cross_against_1m'].notna()) & (df['ema_cross_against_1m'] <= 5)
]
if len(neg3_ema) > 0:
    loss_rate = (neg3_ema['is_win'] == False).sum() / len(neg3_ema) * 100
    print(f"  → {len(neg3_ema)} trades | Loss rate: {loss_rate:.1f}%")

print("\n  Combo: 15m trend đổi + Stoch cross ngược")
trend_stoch = df[
    (df['bars_to_trend_change'].notna()) &
    (df['stoch_cross_against_bar'].notna()) & (df['stoch_cross_against_bar'] <= 15)
]
if len(trend_stoch) > 0:
    loss_rate = (trend_stoch['is_win'] == False).sum() / len(trend_stoch) * 100
    print(f"  → {len(trend_stoch)} trades | Loss rate: {loss_rate:.1f}%")

print("\n  Combo: Price close dưới EMA20 ngược trong ≤5 bar")
early_ema20 = df[
    (df['price_below_ema_slow_1m'].notna()) & (df['price_below_ema_slow_1m'] <= 5)
]
if len(early_ema20) > 0:
    loss_rate = (early_ema20['is_win'] == False).sum() / len(early_ema20) * 100
    avg_pnl = early_ema20['pnl'].mean()
    print(f"  → {len(early_ema20)} trades | Loss rate: {loss_rate:.1f}% | Avg PnL: {avg_pnl:.3f}%")


# --- 12. POTENTIAL EARLY EXIT RULES — BACKTEST IMPACT ---
section("12. MÔ PHỎNG EARLY EXIT RULES")

def simulate_early_exit(df_analysis, rule_name, condition_fn):
    """Simulate: if condition is True AND bar number <= threshold → exit at that bar."""
    would_cut = df_analysis[condition_fn(df_analysis)]
    if len(would_cut) == 0:
        print(f"  {rule_name}: 0 trades bị cắt")
        return
    
    saved_losses = would_cut[would_cut['is_win'] == False]
    killed_wins = would_cut[would_cut['is_win'] == True]
    
    saved_pnl = abs(saved_losses['pnl'].sum()) if len(saved_losses) > 0 else 0
    lost_pnl = killed_wins['pnl'].sum() if len(killed_wins) > 0 else 0
    net = saved_pnl - lost_pnl
    
    print(f"  {rule_name}:")
    print(f"     Cắt: {len(would_cut)} trades | Saved losses: {len(saved_losses)} | Killed wins: {len(killed_wins)}")
    print(f"     PnL saved: +{saved_pnl:.3f}% | PnL lost: -{lost_pnl:.3f}% | NET: {'+' if net>0 else ''}{net:.3f}%")

print()

# Rule A: Stoch cross against within 5 bars → cut
simulate_early_exit(df, "A: Stoch cross ngược ≤5 bar → cắt",
    lambda d: (d['stoch_cross_against_bar'].notna()) & (d['stoch_cross_against_bar'] <= 5))

# Rule B: EMA5<EMA10 (1m) cross against within 5 bars
simulate_early_exit(df, "B: EMA cross ngược 1m ≤5 bar → cắt",
    lambda d: (d['ema_cross_against_1m'].notna()) & (d['ema_cross_against_1m'] <= 5))

# Rule C: Price close below EMA20 within 3 bars
simulate_early_exit(df, "C: Giá qua EMA20 ngược ≤3 bar → cắt",
    lambda d: (d['price_below_ema_slow_1m'].notna()) & (d['price_below_ema_slow_1m'] <= 3))

# Rule D: ≥3 consecutive negative candles from start
simulate_early_exit(df, "D: ≥3 nến ngược liên tiếp từ đầu → cắt",
    lambda d: d['consec_negative_start'] >= 3)

# Rule E: 15m trend reversed during trade
simulate_early_exit(df, "E: 15m trend đảo chiều → cắt",
    lambda d: d['trend_reversed'] == True)

# Rule F: 15m trend neutral (from bullish/bearish) during trade
simulate_early_exit(df, "F: 15m trend → NEUTRAL → cắt",
    lambda d: (d['trend_reversed'] == True) | (d['trend_neutral'] == True))

# Rule G: Stoch cross against ≤5 + EMA cross against ≤10
simulate_early_exit(df, "G: Stoch ngược ≤5 AND EMA ngược ≤10 → cắt",
    lambda d: (d['stoch_cross_against_bar'].notna()) & (d['stoch_cross_against_bar'] <= 5) &
              (d['ema_cross_against_1m'].notna()) & (d['ema_cross_against_1m'] <= 10))

# Rule H: RSI5 diverge within 5 bars
simulate_early_exit(df, "H: RSI5 diverge ≤5 bar → cắt",
    lambda d: (d['rsi5_diverge_bar'].notna()) & (d['rsi5_diverge_bar'] <= 5))

# Rule I: WillR extreme within 5 bars
simulate_early_exit(df, "I: WillR extreme ≤5 bar → cắt",
    lambda d: (d['willr_extreme_bar'].notna()) & (d['willr_extreme_bar'] <= 5))

# Rule J: MAE > 0.05% at 5 bars + Stoch cross against
simulate_early_exit(df, "J: MAE>0.05% tại 5bar + Stoch ngược → cắt",
    lambda d: (d['mae_5'] > 0.05) & (d['stoch_cross_against_bar'].notna()) & (d['stoch_cross_against_bar'] <= 10))

# Rule K: Price qua EMA20 ≤5 + Stoch cross ≤10
simulate_early_exit(df, "K: Giá qua EMA20 ≤5bar + Stoch ngược ≤10bar → cắt",
    lambda d: (d['price_below_ema_slow_1m'].notna()) & (d['price_below_ema_slow_1m'] <= 5) &
              (d['stoch_cross_against_bar'].notna()) & (d['stoch_cross_against_bar'] <= 10))

print(f"\n{'='*70}")
print(f"  DONE — Xem section 12 để chọn rule cắt lệnh tốt nhất")  
print(f"  Rule tốt = NET > 0 (tiết kiệm > mất) + không kill quá nhiều wins")
print(f"{'='*70}")
