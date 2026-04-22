"""
PHÂN TÍCH TOÀN DIỆN CHỈ BÁO KỸ THUẬT CHO GOLD (XAUT/USDT)
============================================================
Dựa trên nghiên cứu từ TradingView (Gold Sniper, AlphaX Prism, AlphaX VPS, 
AlphaX Sniper, APEX ELITE) và các chiến lược gold trading phổ biến.

Chỉ báo được test:
- TIER 1 (Core): EMA alignment, RSI (nhiều period), ADX, Volume
- TIER 2 (Strong): MACD, Bollinger Bands %B, Stochastic, ATR filter
- TIER 3 (New): Keltner/BB Squeeze, Williams %R, CCI, RSI Divergence, 
                 EMA Ribbon (8/21/55/200), Momentum (ROC)

Chạy: python analyze_indicators_full.py
"""

import sys, os, json
import pandas as pd
import numpy as np
from datetime import datetime
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators, calculate_ema, calculate_rsi, calculate_macd, calculate_adx

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_data")

# ═══════════════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════════════

def load_data():
    """Load cached data."""
    path_1m = os.path.join(CACHE_DIR, "XAUT_USDT_1m.csv")
    path_15m = os.path.join(CACHE_DIR, "XAUT_USDT_15m.csv")
    
    df_1m = pd.read_csv(path_1m)
    df_15m = pd.read_csv(path_15m)
    
    for df in [df_1m, df_15m]:
        for c in ['open', 'high', 'low', 'close', 'volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df['time'] = pd.to_numeric(df['time'], errors='coerce')
        df['datetime'] = pd.to_datetime(df['time'], unit='s')
        df['weekday'] = df['datetime'].dt.weekday
    
    df_1m = df_1m[df_1m['weekday'] < 5].reset_index(drop=True)
    df_15m = df_15m[df_15m['weekday'] < 5].reset_index(drop=True)
    
    return df_1m, df_15m


# ═══════════════════════════════════════════════════════════════
#  THÊM TẤT CẢ CHỈ BÁO MỚI
# ═══════════════════════════════════════════════════════════════

def add_all_indicators(df):
    """Thêm tất cả indicators bao gồm cả mới."""
    df = add_indicators(df, 5, 10, 20, 20, 2.0)
    
    # === RSI nhiều period ===
    for p in [3, 5, 7, 9, 14, 21]:
        df[f'rsi_{p}'] = calculate_rsi(df['close'], p)
    
    # === Stochastic (14,3,3) ===
    low14 = df['low'].rolling(14).min()
    high14 = df['high'].rolling(14).max()
    df['stoch_k'] = 100 * (df['close'] - low14) / (high14 - low14).replace(0, np.nan)
    df['stoch_d'] = df['stoch_k'].rolling(3).mean()
    
    # === Williams %R (14) ===
    df['willr'] = -100 * (high14 - df['close']) / (high14 - low14).replace(0, np.nan)
    
    # === CCI (Commodity Channel Index, 20) ===
    tp = (df['high'] + df['low'] + df['close']) / 3
    cci_ma = tp.rolling(20).mean()
    cci_md = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    df['cci'] = (tp - cci_ma) / (0.015 * cci_md).replace(0, np.nan)
    
    # === ATR (14) ===
    tr1 = df['high'] - df['low']
    tr2 = (df['high'] - df['close'].shift(1)).abs()
    tr3 = (df['low'] - df['close'].shift(1)).abs()
    df['atr'] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).rolling(14).mean()
    df['atr_pct'] = df['atr'] / df['close'] * 100
    
    # === Keltner Channel (20, 1.5 ATR) ===
    kc_ema = calculate_ema(df['close'], 20)
    df['kc_upper'] = kc_ema + 1.5 * df['atr']
    df['kc_lower'] = kc_ema - 1.5 * df['atr']
    
    # === BB/KC Squeeze Detection ===
    df['squeeze'] = (df['bb_upper'] < df['kc_upper']) & (df['bb_lower'] > df['kc_lower'])
    df['squeeze_release'] = df['squeeze'].shift(1).fillna(False) & ~df['squeeze']
    
    # === Momentum / Rate of Change (10) ===
    df['roc'] = (df['close'] / df['close'].shift(10) - 1) * 100
    
    # === EMA Ribbon (8/21/55/200) — popular cho gold bots ===
    df['ema_8'] = calculate_ema(df['close'], 8)
    df['ema_21'] = calculate_ema(df['close'], 21)
    df['ema_55'] = calculate_ema(df['close'], 55)
    df['ema_200'] = calculate_ema(df['close'], 200)
    
    # === RSI Slope (momentum of RSI) ===
    df['rsi_slope'] = df['rsi_5'].diff(3)
    
    # === Volume Ratio ===
    df['vol_ratio'] = df['volume'] / df['vol_ma'].replace(0, np.nan)
    
    # === Candle Body Strength ===
    body = (df['close'] - df['open']).abs()
    full_range = (df['high'] - df['low']).replace(0, np.nan)
    df['body_ratio'] = body / full_range
    
    # === BB %B ===
    bb_range = (df['bb_upper'] - df['bb_lower']).replace(0, np.nan)
    df['bb_pctb'] = (df['close'] - df['bb_lower']) / bb_range
    
    return df


# ═══════════════════════════════════════════════════════════════
#  BACKTEST ENGINE (simplified for speed)
# ═══════════════════════════════════════════════════════════════

def precompute_data(df_1m, df_15m):
    """Pre-compute all indicators and trends once."""
    from strategy import detect_trend
    
    print("  ⏳ Pre-computing indicators...", flush=True)
    df_15m_ind = add_all_indicators(df_15m.copy())
    df_1m_ind = add_all_indicators(df_1m.copy())
    
    print("  ⏳ Pre-computing 15m trends...", flush=True)
    trend_cache = {}
    for i in range(21, len(df_15m_ind)):
        window = df_15m_ind.iloc[:i + 1]
        trend = detect_trend(window, 0.15, min_adx=20)
        trend_cache[df_15m_ind.iloc[i]['time']] = trend
    
    times_15m = np.array(sorted(trend_cache.keys()))
    trend_values = [trend_cache[t] for t in times_15m]
    
    print("  ✅ Pre-compute done!\n", flush=True)
    return df_1m_ind, df_15m_ind, times_15m, trend_values


# Global pre-computed data
_precomputed = None

def quick_backtest(df_1m, df_15m, filter_func, skip_hours=[3,4,7]):
    """
    Fast backtest: same logic as main backtest but with custom filter function.
    filter_func(bar, prev, side) -> bool  (True = pass filter)
    """
    global _precomputed
    
    if _precomputed is None:
        _precomputed = precompute_data(df_1m, df_15m)
    
    df_1m_ind, df_15m_ind, times_15m, trend_values = _precomputed
    
    def get_trend_at(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        return trend_values[idx] if idx >= 0 else "NEUTRAL"
    
    trades = []
    in_position = False
    cooldown_until = 0
    position = None
    half_closed = False
    tp_factor = 1.0
    sl_factor = 0.5
    min_rr = 1.5
    cooldown_bars = 60
    lookback = 30
    
    for i in range(lookback, len(df_1m_ind)):
        bar = df_1m_ind.iloc[i]
        ts = bar['time']
        
        # Check position TP/SL
        if in_position and position:
            high, low = bar['high'], bar['low']
            entry = position['entry']
            
            if position['side'] == 'LONG':
                half_tp = entry + (position['tp'] - entry) * 0.5
                if low <= position['sl']:
                    pnl = position.get('pnl_half', 0) if half_closed else ((position['sl'] - entry) / entry) * 100
                    result = 'HALF_TP' if half_closed else 'SL'
                    trades.append({'side': position['side'], 'pnl': pnl, 'result': result, 
                                   'entry_time': position['entry_time']})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
                if not half_closed and high >= half_tp:
                    position['pnl_half'] = ((half_tp - entry) / entry) * 100 * 0.5
                    position['sl'] = entry; half_closed = True
                if high >= position['tp']:
                    pnl = (position.get('pnl_half', 0) + ((position['tp'] - entry) / entry) * 100 * 0.5) if half_closed else ((position['tp'] - entry) / entry) * 100
                    trades.append({'side': position['side'], 'pnl': pnl, 'result': 'TP',
                                   'entry_time': position['entry_time']})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
            
            elif position['side'] == 'SHORT':
                half_tp = entry - (entry - position['tp']) * 0.5
                if high >= position['sl']:
                    pnl = position.get('pnl_half', 0) if half_closed else ((entry - position['sl']) / entry) * 100
                    result = 'HALF_TP' if half_closed else 'SL'
                    trades.append({'side': position['side'], 'pnl': pnl, 'result': result,
                                   'entry_time': position['entry_time']})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
                if not half_closed and low <= half_tp:
                    position['pnl_half'] = ((entry - half_tp) / entry) * 100 * 0.5
                    position['sl'] = entry; half_closed = True
                if low <= position['tp']:
                    pnl = (position.get('pnl_half', 0) + ((entry - position['tp']) / entry) * 100 * 0.5) if half_closed else ((entry - position['tp']) / entry) * 100
                    trades.append({'side': position['side'], 'pnl': pnl, 'result': 'TP',
                                   'entry_time': position['entry_time']})
                    in_position = False; half_closed = False; cooldown_until = i + cooldown_bars; position = None; continue
        
        if in_position or i < cooldown_until:
            continue
        
        trend = get_trend_at(ts)
        if trend == "NEUTRAL":
            continue
        
        # Session filter
        bar_hour = datetime.fromtimestamp(ts).hour
        if bar_hour in skip_hours:
            continue
        
        # Base entry detection (simplified)
        window = df_1m_ind.iloc[max(0, i - lookback):i + 1]
        last = window.iloc[-1]
        prev = window.iloc[-2] if len(window) > 1 else last
        
        close = last['close']
        bb_upper = last['bb_upper']
        bb_lower = last['bb_lower']
        bb_range = bb_upper - bb_lower
        
        if pd.isna(bb_range) or bb_range <= 0:
            continue
        
        bb_pos = (close - bb_lower) / bb_range
        bb_width = last['bb_width']
        
        side = "LONG" if trend == "BULLISH" else "SHORT"
        
        # Base triggers (same as strategy.py)
        trigger = False
        if side == "LONG":
            # Pullback check
            recent_pullback = False
            for k in range(-4, -1):
                if abs(k) < len(window):
                    c = window.iloc[k]
                    if pd.notna(c['bb_lower']) and pd.notna(c['bb_upper']):
                        r = c['bb_upper'] - c['bb_lower']
                        if r > 0 and (c['low'] - c['bb_lower']) / r < 0.15:
                            recent_pullback = True; break
            
            crossed = prev['close'] <= prev['ema_fast'] and close > last['ema_fast']
            ema_cross = prev['ema_fast'] <= prev['ema_mid'] and last['ema_fast'] > last['ema_mid']
            near_slow = bb_range > 0 and abs(last['low'] - last['ema_slow']) / bb_range < 0.15
            bounce_slow = near_slow and close > last['ema_slow']
            
            trigger = ((recent_pullback and crossed) or ema_cross or (bounce_slow and close > last['ema_fast']))
            trigger = trigger and close > last['ema_fast'] and bb_pos < 0.6
            
        elif side == "SHORT":
            recent_rally = False
            for k in range(-4, -1):
                if abs(k) < len(window):
                    c = window.iloc[k]
                    if pd.notna(c['bb_upper']) and pd.notna(c['bb_lower']):
                        r = c['bb_upper'] - c['bb_lower']
                        if r > 0 and (c['bb_upper'] - c['high']) / r < 0.15:
                            recent_rally = True; break
            
            crossed = prev['close'] >= prev['ema_fast'] and close < last['ema_fast']
            ema_cross = prev['ema_fast'] >= prev['ema_mid'] and last['ema_fast'] < last['ema_mid']
            near_slow = bb_range > 0 and abs(last['high'] - last['ema_slow']) / bb_range < 0.15
            reject_slow = near_slow and close < last['ema_slow']
            
            trigger = ((recent_rally and crossed) or ema_cross or (reject_slow and close < last['ema_fast']))
            trigger = trigger and close < last['ema_fast'] and bb_pos > 0.4
        
        if not trigger:
            continue
        
        # Apply custom filter
        if not filter_func(last, prev, side):
            continue
        
        # Check R:R
        if side == "LONG":
            sl = close - bb_width * sl_factor
            tp = close + bb_width * tp_factor
            risk = close - sl
            reward = tp - close
        else:
            sl = close + bb_width * sl_factor
            tp = close - bb_width * tp_factor
            risk = sl - close
            reward = close - tp
        
        if risk <= 0 or reward / risk < min_rr:
            continue
        
        position = {'side': side, 'entry': close, 'tp': tp, 'sl': sl, 
                     'entry_time': ts}
        in_position = True
    
    return trades


def calc_stats(trades):
    """Calculate statistics from trades."""
    if not trades:
        return {'trades': 0, 'wr': 0, 'pnl': 0, 'pf': 0, 'l_wr': 0, 's_wr': 0}
    
    n = len(trades)
    wins = sum(1 for t in trades if t['result'] in ('TP', 'HALF_TP'))
    wr = wins / n * 100
    pnl = sum(t['pnl'] for t in trades)
    
    gross_profit = sum(t['pnl'] for t in trades if t['pnl'] > 0)
    gross_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else 99
    
    longs = [t for t in trades if t['side'] == 'LONG']
    shorts = [t for t in trades if t['side'] == 'SHORT']
    l_wins = sum(1 for t in longs if t['result'] in ('TP', 'HALF_TP'))
    s_wins = sum(1 for t in shorts if t['result'] in ('TP', 'HALF_TP'))
    l_wr = l_wins / len(longs) * 100 if longs else 0
    s_wr = s_wins / len(shorts) * 100 if shorts else 0
    
    return {'trades': n, 'wr': wr, 'pnl': pnl, 'pf': pf, 'l_wr': l_wr, 's_wr': s_wr}


# ═══════════════════════════════════════════════════════════════
#  ĐỊNH NGHĨA TẤT CẢ FILTERS
# ═══════════════════════════════════════════════════════════════

def make_filter_always_true():
    """No filter — baseline."""
    return lambda bar, prev, side: True

def make_rsi_filter(period, long_min, short_max):
    """RSI filter with custom period and thresholds."""
    col = f'rsi_{period}'
    def f(bar, prev, side):
        v = bar.get(col, float('nan'))
        if pd.isna(v): return False
        return v > long_min if side == "LONG" else v < short_max
    return f

def make_macd_filter():
    """MACD histogram direction or line cross."""
    def f(bar, prev, side):
        hist = bar.get('macd_hist', float('nan'))
        prev_hist = prev.get('macd_hist', float('nan'))
        macd_val = bar.get('macd', float('nan'))
        macd_sig = bar.get('macd_signal', float('nan'))
        if pd.isna(hist) or pd.isna(prev_hist): return False
        has_line = pd.notna(macd_val) and pd.notna(macd_sig)
        if side == "LONG":
            return (hist > prev_hist) or (has_line and macd_val > macd_sig)
        return (hist < prev_hist) or (has_line and macd_val < macd_sig)
    return f

def make_volume_filter():
    """Volume > Volume MA."""
    def f(bar, prev, side):
        vol = bar.get('volume', 0)
        vol_ma = bar.get('vol_ma', float('nan'))
        if pd.isna(vol_ma) or vol_ma == 0: return False
        return vol > vol_ma
    return f

def make_candle_filter():
    """Pin bar or Engulfing pattern."""
    def f(bar, prev, side):
        pin = bar.get('pin_bar', 0)
        eng = bar.get('engulfing', 0)
        if side == "LONG": return pin == 1 or eng == 1
        return pin == -1 or eng == -1
    return f

def make_ema_align_filter():
    """Entry TF EMA alignment."""
    def f(bar, prev, side):
        ef, em, es = bar.get('ema_fast', 0), bar.get('ema_mid', 0), bar.get('ema_slow', 0)
        if side == "LONG": return ef > em > es
        return ef < em < es
    return f

def make_momentum_filter():
    """Close momentum - 2/3 recent candles same direction."""
    def f(bar, prev, side):
        # Simplified version using bar data
        if side == "LONG":
            return bar['close'] > bar['open']
        return bar['close'] < bar['open']
    return f

def make_stochastic_filter(ob=80, os_level=20):
    """Stochastic K/D filter."""
    def f(bar, prev, side):
        k = bar.get('stoch_k', float('nan'))
        d = bar.get('stoch_d', float('nan'))
        if pd.isna(k) or pd.isna(d): return False
        if side == "LONG":
            return k < 80 and k > d  # K crossing above D, not overbought
        return k > 20 and k < d  # K crossing below D, not oversold
    return f

def make_stochastic_oversold_filter():
    """Stochastic oversold/overbought reversal zones."""
    def f(bar, prev, side):
        k = bar.get('stoch_k', float('nan'))
        prev_k = prev.get('stoch_k', float('nan'))
        if pd.isna(k) or pd.isna(prev_k): return False
        if side == "LONG":
            return prev_k < 25 and k > prev_k  # Recovering from oversold
        return prev_k > 75 and k < prev_k  # Falling from overbought
    return f

def make_williams_r_filter():
    """Williams %R filter."""
    def f(bar, prev, side):
        wr = bar.get('willr', float('nan'))
        if pd.isna(wr): return False
        if side == "LONG":
            return -80 < wr < -20  # Not extreme, recovering
        return -80 < wr < -20
    return f

def make_cci_filter(long_min=0, short_max=0):
    """CCI (Commodity Channel Index) filter."""
    def f(bar, prev, side):
        cci = bar.get('cci', float('nan'))
        if pd.isna(cci): return False
        if side == "LONG":
            return cci > long_min and cci < 200  # Positive but not extreme
        return cci < short_max and cci > -200
    return f

def make_cci_momentum_filter():
    """CCI momentum direction."""
    def f(bar, prev, side):
        cci = bar.get('cci', float('nan'))
        prev_cci = prev.get('cci', float('nan'))
        if pd.isna(cci) or pd.isna(prev_cci): return False
        if side == "LONG":
            return cci > prev_cci  # CCI rising
        return cci < prev_cci  # CCI falling
    return f

def make_atr_filter(min_pct=0.03):
    """ATR volatility filter — skip low volatility."""
    def f(bar, prev, side):
        atr_pct = bar.get('atr_pct', float('nan'))
        if pd.isna(atr_pct): return False
        return atr_pct > min_pct
    return f

def make_squeeze_release_filter():
    """BB/KC Squeeze release — trade on expansion."""
    def f(bar, prev, side):
        release = bar.get('squeeze_release', False)
        squeeze = bar.get('squeeze', False)
        return release or not squeeze  # Pass if not in squeeze or just released
    return f

def make_no_squeeze_filter():
    """Block trades during BB/KC squeeze."""
    def f(bar, prev, side):
        return not bar.get('squeeze', False)
    return f

def make_roc_filter(long_min=0, short_max=0):
    """Rate of Change (Momentum) filter."""
    def f(bar, prev, side):
        roc = bar.get('roc', float('nan'))
        if pd.isna(roc): return False
        if side == "LONG":
            return roc > long_min
        return roc < short_max
    return f

def make_ema_ribbon_filter():
    """EMA 8/21/55 ribbon alignment (like AlphaX Sniper)."""
    def f(bar, prev, side):
        e8 = bar.get('ema_8', float('nan'))
        e21 = bar.get('ema_21', float('nan'))
        e55 = bar.get('ema_55', float('nan'))
        if pd.isna(e8) or pd.isna(e21) or pd.isna(e55): return False
        if side == "LONG":
            return e8 > e21 > e55
        return e8 < e21 < e55
    return f

def make_ema200_filter():
    """Price above/below EMA 200 (macro trend)."""
    def f(bar, prev, side):
        e200 = bar.get('ema_200', float('nan'))
        if pd.isna(e200): return False
        if side == "LONG":
            return bar['close'] > e200
        return bar['close'] < e200
    return f

def make_rsi_slope_filter():
    """RSI slope (momentum of RSI) filter."""
    def f(bar, prev, side):
        slope = bar.get('rsi_slope', float('nan'))
        if pd.isna(slope): return False
        if side == "LONG":
            return slope > 0  # RSI rising
        return slope < 0  # RSI falling
    return f

def make_vol_spike_filter(mult=1.5):
    """Volume spike filter (volume > mult * MA)."""
    def f(bar, prev, side):
        vol = bar.get('volume', 0)
        vol_ma = bar.get('vol_ma', float('nan'))
        if pd.isna(vol_ma) or vol_ma == 0: return False
        return vol > mult * vol_ma
    return f

def make_body_strength_filter(min_ratio=0.4):
    """Candle body strength — strong directional candles."""
    def f(bar, prev, side):
        ratio = bar.get('body_ratio', float('nan'))
        if pd.isna(ratio): return False
        if ratio < min_ratio: return False
        if side == "LONG":
            return bar['close'] > bar['open']
        return bar['close'] < bar['open']
    return f

def make_bb_pctb_filter():
    """BB %B filter — pullback zone."""
    def f(bar, prev, side):
        pctb = bar.get('bb_pctb', float('nan'))
        if pd.isna(pctb): return False
        if side == "LONG":
            return 0.1 < pctb < 0.5  # In lower half but not extreme
        return 0.5 < pctb < 0.9  # In upper half but not extreme
    return f

def make_combined_filter(filters):
    """Combine multiple filters — ALL must pass."""
    def f(bar, prev, side):
        return all(flt(bar, prev, side) for flt in filters)
    return f

def make_confluence_filter(filters, min_count):
    """Confluence: at least min_count filters must pass."""
    def f(bar, prev, side):
        count = sum(1 for flt in filters if flt(bar, prev, side))
        return count >= min_count
    return f


# ═══════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("  PHÂN TÍCH TOÀN DIỆN CHỈ BÁO KỸ THUẬT CHO GOLD")
    print("  (Dựa trên TradingView Gold Sniper, AlphaX, APEX ELITE)")
    print("=" * 80)
    
    df_1m, df_15m = load_data()
    print(f"\n  Data: {len(df_1m)} nến 1m, {len(df_15m)} nến 15m\n")
    
    # ─── PHASE 1: Test từng chỉ báo riêng lẻ ───────────────────
    print("┌" + "─" * 78 + "┐")
    print("│  PHASE 1: TỪNG CHỈ BÁO RIÊNG LẺ (so với baseline)                          │")
    print("└" + "─" * 78 + "┘")
    
    # Baseline
    print("\n  ⏳ Chạy baseline (không filter)...")
    baseline_trades = quick_backtest(df_1m, df_15m, make_filter_always_true())
    bs = calc_stats(baseline_trades)
    print(f"\n  📊 BASELINE: {bs['trades']} trades, WR={bs['wr']:.1f}%, PnL={bs['pnl']:+.3f}%, PF={bs['pf']:.2f}")
    print(f"     LONG: {bs['l_wr']:.1f}%, SHORT: {bs['s_wr']:.1f}%\n")
    
    # Define all filters to test
    all_filters = {
        # === TIER 1: Core ===
        'RSI(3)>55/<45':       make_rsi_filter(3, 55, 45),
        'RSI(5)>55/<45':       make_rsi_filter(5, 55, 45),
        'RSI(5)>50/<50':       make_rsi_filter(5, 50, 50),
        'RSI(7)>55/<45':       make_rsi_filter(7, 55, 45),
        'RSI(9)>52/<48':       make_rsi_filter(9, 52, 48),
        'RSI(14)>50/<50':      make_rsi_filter(14, 50, 50),
        'MACD':                make_macd_filter(),
        'Volume>MA':           make_volume_filter(),
        'EMA_Align_5/10/20':   make_ema_align_filter(),
        'Candle_Pattern':      make_candle_filter(),
        
        # === TIER 2: Strong ===
        'Stoch_KD':            make_stochastic_filter(),
        'Stoch_OB/OS':         make_stochastic_oversold_filter(),
        'Williams_%R':         make_williams_r_filter(),
        'CCI>0/<0':            make_cci_filter(0, 0),
        'CCI_Momentum':        make_cci_momentum_filter(),
        'ATR>0.03%':           make_atr_filter(0.03),
        'ATR>0.05%':           make_atr_filter(0.05),
        'No_Squeeze':          make_no_squeeze_filter(),
        
        # === TIER 3: Advanced ===
        'EMA_Ribbon_8/21/55':  make_ema_ribbon_filter(),
        'EMA200_Trend':        make_ema200_filter(),
        'ROC>0/<0':            make_roc_filter(0, 0),
        'RSI_Slope':           make_rsi_slope_filter(),
        'Vol_Spike_1.5x':      make_vol_spike_filter(1.5),
        'Body_Strength_0.4':   make_body_strength_filter(0.4),
        'BB_%B_Pullback':      make_bb_pctb_filter(),
    }
    
    results = {}
    total = len(all_filters)
    
    for idx, (name, flt) in enumerate(all_filters.items(), 1):
        print(f"  [{idx}/{total}] Testing {name}...", end=" ", flush=True)
        trades = quick_backtest(df_1m, df_15m, flt)
        s = calc_stats(trades)
        results[name] = s
        delta_wr = s['wr'] - bs['wr']
        delta_pnl = s['pnl'] - bs['pnl']
        icon = "✅" if delta_wr > 1 else ("🔶" if delta_wr > -1 else "❌")
        print(f"{s['trades']:3d} trades, WR={s['wr']:5.1f}% ({delta_wr:+.1f}%), "
              f"PnL={s['pnl']:+.3f}% ({delta_pnl:+.3f}%), PF={s['pf']:.2f} {icon}")
    
    # Sort by WR improvement
    print(f"\n  {'─' * 76}")
    print(f"  📊 XẾP HẠNG THEO WIN RATE (top → bottom):")
    print(f"  {'─' * 76}")
    print(f"  {'Filter':<25} {'Trades':>6} {'WR':>7} {'ΔWR':>7} {'PnL':>9} {'ΔPnL':>9} {'PF':>6} {'L_WR':>6} {'S_WR':>6}")
    print(f"  {'─'*25} {'─'*6} {'─'*7} {'─'*7} {'─'*9} {'─'*9} {'─'*6} {'─'*6} {'─'*6}")
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['wr'], reverse=True)
    for name, s in sorted_results:
        delta_wr = s['wr'] - bs['wr']
        delta_pnl = s['pnl'] - bs['pnl']
        icon = "✅" if delta_wr > 2 else ("🔶" if delta_wr > 0 else "❌")
        print(f"  {name:<25} {s['trades']:>6} {s['wr']:>6.1f}% {delta_wr:>+6.1f}% {s['pnl']:>+8.3f}% {delta_pnl:>+8.3f}% {s['pf']:>5.2f} {s['l_wr']:>5.1f}% {s['s_wr']:>5.1f}% {icon}")
    
    # ─── PHASE 2: Top 10 cặp 2 chỉ báo ──────────────────────
    print(f"\n{'='*80}")
    print("┌" + "─" * 78 + "┐")
    print("│  PHASE 2: CẶP 2 CHỈ BÁO TỐT NHẤT                                           │")
    print("└" + "─" * 78 + "┘")
    
    # Get top 10 individual filters
    top_filters = [(name, all_filters[name]) for name, s in sorted_results[:12] if s['wr'] > bs['wr']]
    
    print(f"\n  Testing {len(top_filters)} filters tốt nhất trong các cặp đôi...\n")
    
    pair_results = {}
    pairs = list(combinations(top_filters, 2))
    
    for idx, ((name1, flt1), (name2, flt2)) in enumerate(pairs, 1):
        combo_name = f"{name1} + {name2}"
        combined = make_combined_filter([flt1, flt2])
        print(f"  [{idx}/{len(pairs)}] {combo_name[:50]}...", end=" ", flush=True)
        trades = quick_backtest(df_1m, df_15m, combined)
        s = calc_stats(trades)
        pair_results[combo_name] = s
        delta_wr = s['wr'] - bs['wr']
        icon = "✅" if delta_wr > 3 else ("🔶" if delta_wr > 0 else "❌")
        print(f"{s['trades']:3d} trades, WR={s['wr']:5.1f}% ({delta_wr:+.1f}%), PnL={s['pnl']:+.3f}%, PF={s['pf']:.2f} {icon}")
    
    # Sort pairs by WR
    print(f"\n  {'─' * 76}")
    print(f"  📊 TOP 15 CẶP 2 CHỈ BÁO:")
    print(f"  {'─' * 76}")
    print(f"  {'Combo':<50} {'Trades':>6} {'WR':>7} {'ΔWR':>7} {'PnL':>9} {'PF':>6}")
    print(f"  {'─'*50} {'─'*6} {'─'*7} {'─'*7} {'─'*9} {'─'*6}")
    
    sorted_pairs = sorted(pair_results.items(), key=lambda x: x[1]['wr'], reverse=True)
    for name, s in sorted_pairs[:15]:
        delta_wr = s['wr'] - bs['wr']
        icon = "✅" if delta_wr > 3 else ("🔶" if delta_wr > 0 else "❌")
        print(f"  {name:<50} {s['trades']:>6} {s['wr']:>6.1f}% {delta_wr:>+6.1f}% {s['pnl']:>+8.3f}% {s['pf']:>5.2f} {icon}")
    
    # ─── PHASE 3: Top 5 bộ 3 chỉ báo ────────────────────────
    print(f"\n{'='*80}")
    print("┌" + "─" * 78 + "┐")
    print("│  PHASE 3: BỘ 3 CHỈ BÁO TỐT NHẤT                                            │")
    print("└" + "─" * 78 + "┘")
    
    # Get top 8 individual filters for triple combos
    top8 = [(name, all_filters[name]) for name, s in sorted_results[:8] if s['wr'] > bs['wr']]
    
    if len(top8) >= 3:
        triples = list(combinations(top8, 3))
        print(f"\n  Testing {len(triples)} bộ 3 từ top 8 filters...\n")
        
        triple_results = {}
        for idx, ((n1, f1), (n2, f2), (n3, f3)) in enumerate(triples, 1):
            combo_name = f"{n1} + {n2} + {n3}"
            combined = make_combined_filter([f1, f2, f3])
            if idx % 5 == 0 or idx == len(triples):
                print(f"  [{idx}/{len(triples)}]...", flush=True)
            trades = quick_backtest(df_1m, df_15m, combined)
            s = calc_stats(trades)
            if s['trades'] >= 20:  # Minimum trades for significance
                triple_results[combo_name] = s
        
        print(f"\n  {'─' * 76}")
        print(f"  📊 TOP 10 BỘ 3 CHỈ BÁO (min 20 trades):")
        print(f"  {'─' * 76}")
        print(f"  {'Combo':<65} {'Tr':>4} {'WR':>6} {'PnL':>9} {'PF':>5}")
        print(f"  {'─'*65} {'─'*4} {'─'*6} {'─'*9} {'─'*5}")
        
        sorted_triples = sorted(triple_results.items(), key=lambda x: x[1]['wr'], reverse=True)
        for name, s in sorted_triples[:10]:
            delta_wr = s['wr'] - bs['wr']
            print(f"  {name:<65} {s['trades']:>4} {s['wr']:>5.1f}% {s['pnl']:>+8.3f}% {s['pf']:>4.2f}")
    
    # ─── PHASE 4: Confluence scoring (like AlphaX) ───────────
    print(f"\n{'='*80}")
    print("┌" + "─" * 78 + "┐")
    print("│  PHASE 4: CONFLUENCE SCORING (kiểu AlphaX — cần X/N filters pass)            │")
    print("└" + "─" * 78 + "┘")
    
    # Use top individual filters
    best_singles = [(name, all_filters[name]) for name, s in sorted_results if s['wr'] > bs['wr']][:8]
    filter_names = [n for n, _ in best_singles]
    filter_funcs = [f for _, f in best_singles]
    
    print(f"\n  Filters used: {', '.join(filter_names)}\n")
    
    for min_conf in range(1, min(len(filter_funcs) + 1, 7)):
        conf_filter = make_confluence_filter(filter_funcs, min_conf)
        trades = quick_backtest(df_1m, df_15m, conf_filter)
        s = calc_stats(trades)
        delta_wr = s['wr'] - bs['wr']
        marker = " <<<" if s['wr'] > bs['wr'] + 3 and s['trades'] >= 30 else ""
        print(f"  min_confluence={min_conf}: {s['trades']:>4} trades, WR={s['wr']:>5.1f}% ({delta_wr:>+5.1f}%), "
              f"PnL={s['pnl']:>+8.3f}%, PF={s['pf']:.2f}, L={s['l_wr']:.1f}%, S={s['s_wr']:.1f}%{marker}")
    
    # ─── PHASE 5: Best overall recommendation ────────────────
    print(f"\n{'='*80}")
    print("┌" + "─" * 78 + "┐")
    print("│  PHASE 5: TÓM TẮT & ĐỀ XUẤT                                                │")
    print("└" + "─" * 78 + "┘")
    
    print(f"\n  BASELINE: {bs['trades']} trades, WR={bs['wr']:.1f}%, PnL={bs['pnl']:+.3f}%, PF={bs['pf']:.2f}")
    
    print(f"\n  🏆 TOP 5 CHỈ BÁO ĐƠN LẺ:")
    for i, (name, s) in enumerate(sorted_results[:5], 1):
        delta_wr = s['wr'] - bs['wr']
        print(f"     {i}. {name}: WR={s['wr']:.1f}% ({delta_wr:+.1f}%), "
              f"PnL={s['pnl']:+.3f}%, {s['trades']} trades")
    
    print(f"\n  🏆 TOP 5 CẶP CHỈ BÁO:")
    for i, (name, s) in enumerate(sorted_pairs[:5], 1):
        delta_wr = s['wr'] - bs['wr']
        print(f"     {i}. {name}")
        print(f"        WR={s['wr']:.1f}% ({delta_wr:+.1f}%), PnL={s['pnl']:+.3f}%, {s['trades']} trades")
    
    if len(top8) >= 3:
        print(f"\n  🏆 TOP 3 BỘ 3 CHỈ BÁO:")
        for i, (name, s) in enumerate(sorted_triples[:3], 1):
            delta_wr = s['wr'] - bs['wr']
            print(f"     {i}. {name}")
            print(f"        WR={s['wr']:.1f}% ({delta_wr:+.1f}%), PnL={s['pnl']:+.3f}%, {s['trades']} trades")
    
    print(f"\n  📌 SO SÁNH VỚI CONFIG HIỆN TẠI:")
    print(f"     Config hiện tại: RSI5>55/<45 + Candle + Volume, conf≥3")
    print(f"     Baseline:        {bs['trades']} trades, WR={bs['wr']:.1f}%, PnL={bs['pnl']:+.3f}%\n")
    
    print("=" * 80)


if __name__ == "__main__":
    main()
