"""
Backtest & Analysis — XAUT/USDT
Lấy data 1 tháng (trừ T7/CN), phân tích strategy trên 1m entry + 15m trend.
Cache data vào CSV để lần sau không cần gọi API.
"""

import sys
import os
import time
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mexc_api import MexcAPI
from indicators import add_indicators
from strategy import detect_trend, detect_entry
from regime_detector import RegimeDetector

# Thư mục cache data
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_data")


# ═══════════════════════════════════════════════════════════════
#  1. LẤY DATA + CACHE
# ═══════════════════════════════════════════════════════════════

def _cache_path(symbol: str, interval: str) -> str:
    """Tạo đường dẫn file cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{symbol}_{interval}.csv")


def save_cache(df: pd.DataFrame, symbol: str, interval: str):
    """Lưu data vào CSV cache."""
    path = _cache_path(symbol, interval)
    df.to_csv(path, index=False)
    print(f"  💾 Đã lưu cache: {path} ({len(df)} candles)")


def load_cache(symbol: str, interval: str) -> pd.DataFrame:
    """Load data từ CSV cache. Trả về empty DataFrame nếu không có."""
    path = _cache_path(symbol, interval)
    if os.path.exists(path):
        df = pd.read_csv(path)
        # Ép kiểu cột số
        for c in ['open', 'high', 'low', 'close', 'volume']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        if 'time' in df.columns:
            df['time'] = pd.to_numeric(df['time'], errors='coerce')
        df = df.sort_values('time').reset_index(drop=True)
        return df
    return pd.DataFrame()

def fetch_klines_batch(api: MexcAPI, symbol: str, interval: str,
                       start_ts: int, end_ts: int) -> pd.DataFrame:
    """Fetch klines in batches (MEXC max ~2000 candles per request)."""
    all_rows = []
    interval_sec = api.INTERVAL_SECONDS.get(interval, 60)
    batch_size = 1500
    current_start = start_ts

    while current_start < end_ts:
        current_end = min(current_start + batch_size * interval_sec, end_ts)
        mexc_interval = api.INTERVALS.get(interval, interval)
        url = f"{api.PUBLIC_BASE}/api/v1/contract/kline/{symbol}"
        params = {"interval": mexc_interval, "start": current_start, "end": current_end}

        try:
            resp = api.session.get(url, params=params, timeout=20)
            data = resp.json()
            if data.get("success") and data.get("data"):
                raw = data["data"]
                if isinstance(raw, dict) and 'time' in raw:
                    times = raw.get('time', [])
                    if times:
                        batch_df = pd.DataFrame({
                            'time': times,
                            'open': [float(x) for x in raw.get('open', [])],
                            'high': [float(x) for x in raw.get('high', [])],
                            'low': [float(x) for x in raw.get('low', [])],
                            'close': [float(x) for x in raw.get('close', [])],
                            'volume': [float(x) for x in raw.get('vol', [])]
                        })
                        all_rows.append(batch_df)
                        print(f"  [{interval}] Batch {datetime.fromtimestamp(current_start).strftime('%m/%d')} -> "
                              f"{datetime.fromtimestamp(current_end).strftime('%m/%d')}: {len(batch_df)} candles")
        except Exception as e:
            print(f"  [ERROR] {e}")

        current_start = current_end
        time.sleep(0.3)  # Rate limit

    if not all_rows:
        return pd.DataFrame()

    df = pd.concat(all_rows, ignore_index=True)
    df = df.drop_duplicates(subset='time').sort_values('time').reset_index(drop=True)
    return df


def filter_weekdays(df: pd.DataFrame) -> pd.DataFrame:
    """Remove Saturday and Sunday candles."""
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['time'], unit='s')
    df['weekday'] = df['datetime'].dt.weekday  # 0=Mon, 5=Sat, 6=Sun
    df = df[df['weekday'] < 5].drop(columns=['weekday']).reset_index(drop=True)
    return df


# ═══════════════════════════════════════════════════════════════
#  2. BACKTEST ENGINE
# ═══════════════════════════════════════════════════════════════

def run_backtest(df_1m: pd.DataFrame, df_15m: pd.DataFrame,
                 tp_factor=1.0, sl_factor=0.5, min_rr=1.5,
                 ema_fast=5, ema_mid=10, ema_slow=20,
                 bb_period=20, bb_std=2.0, cooldown_bars=60,
                 min_ema_spread=0.15,
                 min_adx=20,
                 use_macd_filter=True,
                 use_willr_filter=True,
                 willr_low=-85,
                 willr_high=-15,
                 use_atr_filter=True,
                 use_rsi5_filter=True,
                 rsi5_long_min=55,
                 rsi5_short_max=45,
                 min_atr_pct=0.03,
                 min_confluence=3,
                 use_stoch_filter=True,
                 use_session_filter=False,
                 skip_hours=None,
                 use_trend_exit=False,
                 use_hmm_regime=False,
                 hmm_n_states=3,
                 hmm_lookback=500,
                 hmm_retrain_bars=100,
                 hmm_allow_volatile=False,
                 use_ob_os_blocker=False,
                 ob_rsi14_threshold=85,
                 os_rsi14_threshold=15,
                 ob_stoch_threshold=80,
                 os_stoch_threshold=20,
                 min_bb_width=0,
                 use_ema5_direction=False):
    """
    Simulate the strategy bar-by-bar on 1m data with 15m trend.
    Returns list of trades and statistics.
    """
    # Add indicators to full datasets
    df_15m_ind = add_indicators(df_15m, ema_fast, ema_mid, ema_slow, bb_period, bb_std)
    df_1m_ind = add_indicators(df_1m, ema_fast, ema_mid, ema_slow, bb_period, bb_std)

    trades = []
    in_position = False
    cooldown_until = 0
    position = None
    half_closed = False  # Đã chốt 50% chưa

    # ─── HMM Regime Detection (walk-forward on 15m) ────────
    regime_cache = {}
    if use_hmm_regime:
        print(f"  HMM Regime: {hmm_n_states} states, lookback={hmm_lookback}, retrain={hmm_retrain_bars}")
        detector = RegimeDetector(n_states=hmm_n_states, lookback=hmm_lookback,
                                  retrain_interval=hmm_retrain_bars)
        regime_series = detector.get_regime_series(df_15m_ind)
        for idx_r in range(len(df_15m_ind)):
            regime_cache[df_15m_ind.iloc[idx_r]['time']] = regime_series.iloc[idx_r]
        # Print regime stats
        stats_r = detector.get_state_stats(df_15m_ind)
        if stats_r:
            print(f"  Regime distribution:")
            for label, s in stats_r.items():
                print(f"    {label}: {s['pct']:.1f}% ({s['count']} bars) | vol={s['mean_vol']:.6f} | HL={s['mean_hl_range']:.4f}% | dir={s.get('mean_dir_consistency', 0):.4f}")

    # Pre-compute 15m trend for each 15m bar
    trend_cache = {}
    bar_15m_cache = {}  # Cache 15m bar data for OB/OS blocker
    for i in range(21, len(df_15m_ind)):
        window = df_15m_ind.iloc[:i + 1]
        trend = detect_trend(window, min_ema_spread, min_adx=min_adx)
        trend_cache[df_15m_ind.iloc[i]['time']] = trend
        bar_15m_cache[df_15m_ind.iloc[i]['time']] = df_15m_ind.iloc[i]

    # Map each 1m bar to the latest 15m bar
    times_15m = sorted(trend_cache.keys())

    def get_trend_at(ts):
        """Get the latest 15m trend at or before timestamp ts."""
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        if idx < 0:
            return "NEUTRAL"
        return trend_cache[times_15m[idx]]

    def get_15m_bar_at(ts):
        """Get the latest 15m bar (with indicators) at or before timestamp ts."""
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        if idx < 0:
            return None
        return bar_15m_cache.get(times_15m[idx])

    def get_regime_at(ts):
        """Get the latest 15m regime at or before timestamp ts."""
        if not regime_cache:
            return "UNKNOWN"
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        if idx < 0:
            return "UNKNOWN"
        return regime_cache.get(times_15m[idx], "UNKNOWN")
        if idx < 0:
            return "UNKNOWN"
        return regime_cache.get(times_15m[idx], "UNKNOWN")

    print(f"\n{'='*60}")
    print(f"  BACKTEST: {len(df_1m_ind)} nến 1m, {len(df_15m_ind)} nến 15m")
    print(f"  Params: TP={tp_factor}, SL={sl_factor}, MinRR={min_rr}, EMA_spread_15m={min_ema_spread}")
    print(f"  EMA: {ema_fast}/{ema_mid}/{ema_slow}, BB: {bb_period}/{bb_std}")
    print(f"{'='*60}\n")

    # Walk through 1m bars
    lookback = max(30, bb_period + 5)

    for i in range(lookback, len(df_1m_ind)):
        bar = df_1m_ind.iloc[i]
        ts = bar['time']

        # Check if position hit TP/SL
        if in_position and position:
            high = bar['high']
            low = bar['low']
            entry = position['entry']
            half_tp = entry + (position['tp'] - entry) * 0.5  # 50% TP

            if position['side'] == 'LONG':
                # Check SL first
                if low <= position['sl']:
                    if half_closed:
                        # Đã chốt 50% trước đó, phần còn lại SL tại entry (breakeven)
                        pnl_pct = position['pnl_half']  # Giữ lời từ nửa đầu
                        position['exit'] = position['sl']
                        position['result'] = 'HALF_TP'
                    else:
                        pnl_pct = ((position['sl'] - entry) / entry) * 100
                        position['exit'] = position['sl']
                        position['result'] = 'SL'
                    position['exit_time'] = ts
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False
                    half_closed = False
                    cooldown_until = i + cooldown_bars
                    position = None
                    continue

                # Check 50% TP → chốt nửa + dời SL về entry
                if not half_closed and high >= half_tp:
                    half_pnl = ((half_tp - entry) / entry) * 100 * 0.5  # 50% vol × 50% TP
                    position['pnl_half'] = half_pnl
                    position['sl'] = entry  # Dời SL về entry (breakeven)
                    half_closed = True

                # Check full TP
                if high >= position['tp']:
                    if half_closed:
                        # Nửa còn lại đạt TP
                        pnl_remain = ((position['tp'] - entry) / entry) * 100 * 0.5
                        pnl_pct = position['pnl_half'] + pnl_remain
                    else:
                        pnl_pct = ((position['tp'] - entry) / entry) * 100
                    position['exit'] = position['tp']
                    position['exit_time'] = ts
                    position['result'] = 'TP'
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False
                    half_closed = False
                    cooldown_until = i + cooldown_bars
                    position = None
                    continue

            elif position['side'] == 'SHORT':
                half_tp = entry - (entry - position['tp']) * 0.5  # 50% TP cho SHORT

                # Check SL first
                if high >= position['sl']:
                    if half_closed:
                        pnl_pct = position['pnl_half']
                        position['exit'] = position['sl']
                        position['result'] = 'HALF_TP'
                    else:
                        pnl_pct = ((entry - position['sl']) / entry) * 100
                        position['exit'] = position['sl']
                        position['result'] = 'SL'
                    position['exit_time'] = ts
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False
                    half_closed = False
                    cooldown_until = i + cooldown_bars
                    position = None
                    continue

                # Check 50% TP → chốt nửa + dời SL về entry
                if not half_closed and low <= half_tp:
                    half_pnl = ((entry - half_tp) / entry) * 100 * 0.5
                    position['pnl_half'] = half_pnl
                    position['sl'] = entry  # Dời SL về entry (breakeven)
                    half_closed = True

                # Check full TP
                if low <= position['tp']:
                    if half_closed:
                        pnl_remain = ((entry - position['tp']) / entry) * 100 * 0.5
                        pnl_pct = position['pnl_half'] + pnl_remain
                    else:
                        pnl_pct = ((entry - position['tp']) / entry) * 100
                    position['exit'] = position['tp']
                    position['exit_time'] = ts
                    position['result'] = 'TP'
                    position['pnl_pct'] = pnl_pct
                    position['duration'] = (ts - position['entry_time']) / 60
                    trades.append(position)
                    in_position = False
                    half_closed = False
                    cooldown_until = i + cooldown_bars
                    position = None
                    continue

        # Check trend exit: nếu 15m trend → NEUTRAL → đóng lệnh tại market
        if in_position and position and use_trend_exit:
            current_trend = get_trend_at(ts)
            expected_trend = "BULLISH" if position['side'] == 'LONG' else "BEARISH"
            if current_trend != expected_trend:
                # Trend đã đổi → đóng lệnh tại giá close hiện tại
                entry = position['entry']
                exit_price = bar['close']
                if half_closed:
                    if position['side'] == 'LONG':
                        pnl_remain = ((exit_price - entry) / entry) * 100 * 0.5
                    else:
                        pnl_remain = ((entry - exit_price) / entry) * 100 * 0.5
                    pnl_pct = position.get('pnl_half', 0) + pnl_remain
                else:
                    if position['side'] == 'LONG':
                        pnl_pct = ((exit_price - entry) / entry) * 100
                    else:
                        pnl_pct = ((entry - exit_price) / entry) * 100
                position['exit'] = exit_price
                position['exit_time'] = ts
                position['result'] = 'TREND_EXIT'
                position['pnl_pct'] = pnl_pct
                position['duration'] = (ts - position['entry_time']) / 60
                trades.append(position)
                in_position = False
                half_closed = False
                cooldown_until = i + cooldown_bars
                position = None
                continue

        # Skip if in position or cooldown
        if in_position or i < cooldown_until:
            continue

        # Get 15m trend
        trend = get_trend_at(ts)

        # HMM Regime gate: adjust confluence requirement based on regime
        effective_confluence = min_confluence
        if use_hmm_regime:
            regime = get_regime_at(ts)
            if regime == "RANGING":
                pass  # Variant F: cho RANGING qua bình thường
            elif regime == "VOLATILE":
                effective_confluence = min_confluence + 1  # Soft: require +1 confluence

        # Session filter: skip bad hours
        if use_session_filter and skip_hours:
            bar_hour = datetime.fromtimestamp(ts).hour
            if bar_hour in skip_hours:
                continue

        # OB/OS blocker on 15m: RSI14 + Stoch combo
        if use_ob_os_blocker:
            bar_15m = get_15m_bar_at(ts)
            if bar_15m is not None:
                rsi14_15m = bar_15m.get('rsi', float('nan'))
                stoch_k_15m = bar_15m.get('stoch_k', float('nan'))
                if pd.notna(rsi14_15m) and pd.notna(stoch_k_15m):
                    if trend == "BULLISH" and rsi14_15m > ob_rsi14_threshold and stoch_k_15m > ob_stoch_threshold:
                        continue
                    if trend == "BEARISH" and rsi14_15m < os_rsi14_threshold and stoch_k_15m < os_stoch_threshold:
                        continue

        # EMA5 15m direction: LONG chỉ khi EMA5 đang tăng, SHORT chỉ khi đang giảm
        if use_ema5_direction:
            bar_15m = get_15m_bar_at(ts)
            if bar_15m is not None:
                idx_15m = np.searchsorted(times_15m, ts, side='right') - 1
                if idx_15m >= 1:
                    ema5_now = bar_15m.get('ema_fast', float('nan'))
                    prev_15m = bar_15m_cache.get(times_15m[idx_15m - 1])
                    if prev_15m is not None:
                        ema5_prev = prev_15m.get('ema_fast', float('nan'))
                        if pd.notna(ema5_now) and pd.notna(ema5_prev):
                            if trend == "BULLISH" and ema5_now <= ema5_prev:
                                continue
                            if trend == "BEARISH" and ema5_now >= ema5_prev:
                                continue

        # Try to detect entry on recent 1m window
        window = df_1m_ind.iloc[max(0, i - lookback):i + 1].copy().reset_index(drop=True)
        signal = detect_entry(window, trend, tp_factor, sl_factor, min_rr,
                              use_macd_filter=use_macd_filter,
                              use_willr_filter=use_willr_filter,
                              willr_low=willr_low,
                              willr_high=willr_high,
                              use_atr_filter=use_atr_filter,
                              use_rsi5_filter=use_rsi5_filter,
                              rsi5_long_min=rsi5_long_min,
                              rsi5_short_max=rsi5_short_max,
                              min_atr_pct=min_atr_pct,
                              min_confluence=effective_confluence if use_hmm_regime else min_confluence,
                              use_stoch_filter=use_stoch_filter,
                              min_bb_width=min_bb_width)

        if signal:
            position = {
                'side': signal.side,
                'entry': signal.entry_price,
                'tp': signal.take_profit,
                'sl': signal.stop_loss,
                'entry_time': ts,
                'trend': trend,
                'regime': get_regime_at(ts) if use_hmm_regime else 'N/A',
                'reason': signal.reason,
                'bb_width': bar.get('bb_width', 0),
                'score': signal.score,
                'rsi5': bar.get('rsi5', float('nan')),
                'willr': bar.get('willr', float('nan')),
                'adx': bar.get('adx', float('nan')),
                'atr_pct': bar.get('atr_pct', float('nan')),
                'stoch_k': bar.get('stoch_k', float('nan')),
                'macd_hist': bar.get('macd_hist', float('nan')),
            }
            in_position = True

    # Close any open position at last bar price
    if in_position and position:
        last = df_1m_ind.iloc[-1]
        if half_closed:
            if position['side'] == 'LONG':
                pnl_remain = ((last['close'] - position['entry']) / position['entry']) * 100 * 0.5
            else:
                pnl_remain = ((position['entry'] - last['close']) / position['entry']) * 100 * 0.5
            pnl_pct = position.get('pnl_half', 0) + pnl_remain
        else:
            if position['side'] == 'LONG':
                pnl_pct = ((last['close'] - position['entry']) / position['entry']) * 100
            else:
                pnl_pct = ((position['entry'] - last['close']) / position['entry']) * 100
        position['exit'] = last['close']
        position['exit_time'] = last['time']
        position['result'] = 'OPEN'
        position['pnl_pct'] = pnl_pct
        position['duration'] = (last['time'] - position['entry_time']) / 60
        trades.append(position)

    return trades, df_1m_ind, df_15m_ind


# ═══════════════════════════════════════════════════════════════
#  3. PHÂN TÍCH KẾT QUẢ
# ═══════════════════════════════════════════════════════════════

def analyze_trades(trades: list) -> dict:
    if not trades:
        return {}

    df = pd.DataFrame(trades)
    total = len(df)
    completed = df[df['result'].isin(['TP', 'SL', 'HALF_TP', 'TREND_EXIT'])]
    tp_trades = df[df['result'] == 'TP']
    sl_trades = df[df['result'] == 'SL']
    half_tp_trades = df[df['result'] == 'HALF_TP']
    trend_exit_trades = df[df['result'] == 'TREND_EXIT']
    trend_exit_wins = trend_exit_trades[trend_exit_trades['pnl_pct'] >= 0]
    trend_exit_losses = trend_exit_trades[trend_exit_trades['pnl_pct'] < 0]

    wins = len(tp_trades) + len(half_tp_trades) + len(trend_exit_wins)
    losses = len(sl_trades) + len(trend_exit_losses)
    winrate = wins / len(completed) * 100 if len(completed) > 0 else 0

    total_pnl = df['pnl_pct'].sum()
    avg_pnl = df['pnl_pct'].mean()
    avg_win = tp_trades['pnl_pct'].mean() if len(tp_trades) > 0 else 0
    avg_loss = sl_trades['pnl_pct'].mean() if len(sl_trades) > 0 else 0
    avg_duration = df['duration'].mean()

    max_dd = 0
    peak = 0
    cum_pnl = 0
    for _, t in df.iterrows():
        cum_pnl += t['pnl_pct']
        if cum_pnl > peak:
            peak = cum_pnl
        dd = peak - cum_pnl
        if dd > max_dd:
            max_dd = dd

    # Consecutive losses
    max_consec_loss = 0
    curr_consec = 0
    for _, t in df.iterrows():
        if t['result'] == 'SL':
            curr_consec += 1
            max_consec_loss = max(max_consec_loss, curr_consec)
        else:
            curr_consec = 0

    long_trades = df[df['side'] == 'LONG']
    short_trades = df[df['side'] == 'SHORT']
    long_completed = long_trades[long_trades['result'].isin(['TP', 'SL', 'HALF_TP', 'TREND_EXIT'])]
    short_completed = short_trades[short_trades['result'].isin(['TP', 'SL', 'HALF_TP', 'TREND_EXIT'])]
    long_wins = long_trades[(long_trades['result'].isin(['TP', 'HALF_TP'])) | ((long_trades['result'] == 'TREND_EXIT') & (long_trades['pnl_pct'] >= 0))]
    short_wins = short_trades[(short_trades['result'].isin(['TP', 'HALF_TP'])) | ((short_trades['result'] == 'TREND_EXIT') & (short_trades['pnl_pct'] >= 0))]
    long_wr = len(long_wins) / len(long_completed) * 100 if len(long_completed) > 0 else 0
    short_wr = len(short_wins) / len(short_completed) * 100 if len(short_completed) > 0 else 0

    return {
        'total': total,
        'completed': len(completed),
        'wins': wins,
        'full_tp': len(tp_trades),
        'half_tp': len(half_tp_trades),
        'trend_exit': len(trend_exit_trades),
        'losses': losses,
        'winrate': winrate,
        'total_pnl': total_pnl,
        'avg_pnl': avg_pnl,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'avg_duration_min': avg_duration,
        'max_drawdown': max_dd,
        'max_consec_loss': max_consec_loss,
        'long_count': len(long_trades),
        'short_count': len(short_trades),
        'long_winrate': long_wr,
        'short_winrate': short_wr,
        'long_pnl': long_trades['pnl_pct'].sum() if len(long_trades) > 0 else 0,
        'short_pnl': short_trades['pnl_pct'].sum() if len(short_trades) > 0 else 0,
    }


def analyze_indicators(df_1m: pd.DataFrame, df_15m: pd.DataFrame,
                       entry_tf: str = "15m", trend_tf: str = "1h"):
    """Phân tích chi tiết chỉ báo kỹ thuật."""
    print(f"\n{'='*60}")
    print(f"  PHÂN TÍCH CHỈ BÁO KỸ THUẬT")
    print(f"{'='*60}")

    for label, df in [(f"{entry_tf} (Entry TF)", df_1m), (f"{trend_tf} (Trend TF)", df_15m)]:
        print(f"\n{'─'*40}")
        print(f"  📊 {label} — {len(df)} candles")
        print(f"{'─'*40}")

        last = df.iloc[-1]
        close = last['close']

        # Price stats
        print(f"\n  💲 GIÁ:")
        print(f"     Close hiện tại:  {close:,.2f}")
        print(f"     High tháng:      {df['high'].max():,.2f}")
        print(f"     Low tháng:       {df['low'].min():,.2f}")
        print(f"     Range tháng:     {df['high'].max() - df['low'].min():,.2f}")
        print(f"     Avg volume:      {df['volume'].mean():,.0f}")

        # EMA Analysis
        ema5 = last.get('ema_fast', float('nan'))
        ema10 = last.get('ema_mid', float('nan'))
        ema20 = last.get('ema_slow', float('nan'))

        print(f"\n  📈 EMA:")
        print(f"     EMA5:   {ema5:,.2f}  (gap vs close: {(close - ema5):+,.2f} | {(close - ema5)/close*100:+.3f}%)")
        print(f"     EMA10:  {ema10:,.2f}  (gap vs close: {(close - ema10):+,.2f} | {(close - ema10)/close*100:+.3f}%)")
        print(f"     EMA20:  {ema20:,.2f}  (gap vs close: {(close - ema20):+,.2f} | {(close - ema20)/close*100:+.3f}%)")

        if ema5 > ema10 > ema20:
            print(f"     → Sắp xếp: BULLISH (EMA5 > EMA10 > EMA20) ✅")
        elif ema5 < ema10 < ema20:
            print(f"     → Sắp xếp: BEARISH (EMA5 < EMA10 < EMA20) 🔻")
        else:
            print(f"     → Sắp xếp: MIXED / NEUTRAL ⚠️")

        # EMA crossover frequency
        ema5_cross_10_up = 0
        ema5_cross_10_down = 0
        for i in range(1, len(df)):
            if pd.notna(df.iloc[i-1]['ema_fast']) and pd.notna(df.iloc[i]['ema_fast']):
                if df.iloc[i-1]['ema_fast'] <= df.iloc[i-1]['ema_mid'] and df.iloc[i]['ema_fast'] > df.iloc[i]['ema_mid']:
                    ema5_cross_10_up += 1
                elif df.iloc[i-1]['ema_fast'] >= df.iloc[i-1]['ema_mid'] and df.iloc[i]['ema_fast'] < df.iloc[i]['ema_mid']:
                    ema5_cross_10_down += 1
        print(f"     EMA5 x EMA10 crossover lên: {ema5_cross_10_up} lần")
        print(f"     EMA5 x EMA10 crossover xuống: {ema5_cross_10_down} lần")

        # EMA gap stats (to check how tight EMAs are)
        ema_gap_5_10 = (df['ema_fast'] - df['ema_mid']).dropna()
        ema_gap_10_20 = (df['ema_mid'] - df['ema_slow']).dropna()
        print(f"     Gap EMA5-EMA10: mean={ema_gap_5_10.mean():+,.4f}, std={ema_gap_5_10.std():,.4f}")
        print(f"     Gap EMA10-EMA20: mean={ema_gap_10_20.mean():+,.4f}, std={ema_gap_10_20.std():,.4f}")

        # Bollinger Bands Analysis
        bb_upper = last.get('bb_upper', float('nan'))
        bb_middle = last.get('bb_middle', float('nan'))
        bb_lower = last.get('bb_lower', float('nan'))
        bb_width = last.get('bb_width', float('nan'))

        print(f"\n  📐 BOLLINGER BANDS (20, 2):")
        print(f"     Upper:   {bb_upper:,.2f}")
        print(f"     Middle:  {bb_middle:,.2f}")
        print(f"     Lower:   {bb_lower:,.2f}")
        print(f"     Width:   {bb_width:,.2f}")

        if bb_upper != bb_lower:
            bb_pos = (close - bb_lower) / (bb_upper - bb_lower)
            print(f"     Vị trí %B: {bb_pos:.2%}")
            if bb_pos > 0.8:
                print(f"     → Giá gần upper BB — CẨN THẬN (quá mua?) ⚠️")
            elif bb_pos < 0.2:
                print(f"     → Giá gần lower BB — CẨN THẬN (quá bán?) ⚠️")
            else:
                print(f"     → Giá trong vùng trung tính")

        # BB width statistics (volatility)
        bb_widths = df['bb_width'].dropna()
        if len(bb_widths) > 0:
            print(f"     Width trung bình:  {bb_widths.mean():,.2f}")
            print(f"     Width thấp nhất:   {bb_widths.min():,.2f}")
            print(f"     Width cao nhất:    {bb_widths.max():,.2f}")
            print(f"     Width hiện tại percentile: {(bb_widths < bb_width).mean()*100:.0f}%")

            # Squeeze detection (low volatility)
            squeeze_threshold = bb_widths.quantile(0.2)
            squeeze_count = (bb_widths < squeeze_threshold).sum()
            print(f"     Số nến BB squeeze (<P20): {squeeze_count} ({squeeze_count/len(bb_widths)*100:.1f}%)")

        # Touch BB stats
        touch_upper = ((df['high'] >= df['bb_upper']) & df['bb_upper'].notna()).sum()
        touch_lower = ((df['low'] <= df['bb_lower']) & df['bb_lower'].notna()).sum()
        print(f"     Chạm upper BB: {touch_upper} lần")
        print(f"     Chạm lower BB: {touch_lower} lần")

    # Trend distribution on 15m
    print(f"\n{'─'*40}")
    print(f"  📊 PHÂN BỐ XU HƯỚNG (15m)")
    print(f"{'─'*40}")

    trends = []
    for i in range(21, len(df_15m)):
        window = df_15m.iloc[:i + 1]
        t = detect_trend(window)
        trends.append(t)

    trend_series = pd.Series(trends)
    for t in ['BULLISH', 'BEARISH', 'NEUTRAL']:
        count = (trend_series == t).sum()
        pct = count / len(trend_series) * 100 if len(trend_series) > 0 else 0
        print(f"     {t:10s}: {count:4d} nến ({pct:.1f}%)")


def print_report(trades: list, stats: dict):
    print(f"\n{'='*60}")
    print(f"  KẾT QUẢ BACKTEST")
    print(f"{'='*60}")

    if not stats:
        print("  ❌ Không có giao dịch nào!")
        return

    print(f"\n  📊 TỔNG QUAN:")
    print(f"     Tổng giao dịch:        {stats['total']}")
    print(f"     Hoàn thành (TP/SL):    {stats['completed']}")
    print(f"     Full TP:               {stats.get('full_tp', stats['wins'])}")
    print(f"     Half TP (BE):          {stats.get('half_tp', 0)}")
    print(f"     Trend Exit:            {stats.get('trend_exit', 0)}")
    print(f"     Thua (SL):             {stats['losses']}")
    print(f"     Win Rate:              {stats['winrate']:.1f}%")

    print(f"\n  💰 LỢI NHUẬN:")
    print(f"     Tổng PnL:              {stats['total_pnl']:+.3f}%")
    print(f"     Trung bình/lệnh:       {stats['avg_pnl']:+.3f}%")
    print(f"     TB lệnh thắng:         {stats['avg_win']:+.3f}%")
    print(f"     TB lệnh thua:          {stats['avg_loss']:+.3f}%")
    print(f"     Max Drawdown:          {stats['max_drawdown']:.3f}%")
    print(f"     Chuỗi thua dài nhất:   {stats['max_consec_loss']}")
    print(f"     TB thời gian/lệnh:     {stats['avg_duration_min']:.1f} phút")

    print(f"\n  📈 LONG vs SHORT:")
    print(f"     LONG:  {stats['long_count']} lệnh, WR: {stats['long_winrate']:.1f}%, PnL: {stats['long_pnl']:+.3f}%")
    print(f"     SHORT: {stats['short_count']} lệnh, WR: {stats['short_winrate']:.1f}%, PnL: {stats['short_pnl']:+.3f}%")

    if stats['avg_loss'] != 0:
        rr = abs(stats['avg_win'] / stats['avg_loss']) if stats['avg_loss'] != 0 else 0
        print(f"     Thực tế R:R ratio:     {rr:.2f}")

    # Profit factor
    gross_profit = sum(t['pnl_pct'] for t in trades if t['pnl_pct'] > 0)
    gross_loss = abs(sum(t['pnl_pct'] for t in trades if t['pnl_pct'] < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    print(f"     Profit Factor:         {pf:.2f}")

    # Print trade details
    print(f"\n  📋 CHI TIẾT CÁC GIAO DỊCH:")
    print(f"  {'#':>3} {'Side':>5} {'Entry':>10} {'Exit':>10} {'TP':>10} {'SL':>10} {'Result':>6} {'PnL%':>8} {'Mins':>6} {'Reason'}")
    print(f"  {'─'*100}")

    for i, t in enumerate(trades):
        entry_dt = datetime.fromtimestamp(t['entry_time']).strftime('%m/%d %H:%M')
        result_emoji = '✅' if t['result'] == 'TP' else ('🔶' if t['result'] == 'HALF_TP' else ('🔄' if t['result'] == 'TREND_EXIT' else ('❌' if t['result'] == 'SL' else '⏳')))
        print(f"  {i+1:3d} {t['side']:>5} {t['entry']:10.2f} {t['exit']:10.2f} "
              f"{t['tp']:10.2f} {t['sl']:10.2f} {result_emoji}{t['result']:>4} "
              f"{t['pnl_pct']:+7.3f}% {t['duration']:5.0f}m  {t.get('reason', '')[:40]}")

    # Trade by hour analysis
    print(f"\n  ⏰ PHÂN BỐ THEO GIỜ:")
    hours = {}
    for t in trades:
        h = datetime.fromtimestamp(t['entry_time']).hour
        if h not in hours:
            hours[h] = {'count': 0, 'wins': 0, 'pnl': 0}
        hours[h]['count'] += 1
        if t['result'] == 'TP':
            hours[h]['wins'] += 1
        hours[h]['pnl'] += t['pnl_pct']

    for h in sorted(hours.keys()):
        d = hours[h]
        wr = d['wins'] / d['count'] * 100 if d['count'] > 0 else 0
        print(f"     {h:02d}:00 — {d['count']:3d} lệnh, WR: {wr:5.1f}%, PnL: {d['pnl']:+.3f}%")

    # Trade by day of week
    print(f"\n  📅 PHÂN BỐ THEO NGÀY:")
    days_map = {0: 'Thứ 2', 1: 'Thứ 3', 2: 'Thứ 4', 3: 'Thứ 5', 4: 'Thứ 6'}
    days = {}
    for t in trades:
        d = datetime.fromtimestamp(t['entry_time']).weekday()
        if d not in days:
            days[d] = {'count': 0, 'wins': 0, 'pnl': 0}
        days[d]['count'] += 1
        if t['result'] == 'TP':
            days[d]['wins'] += 1
        days[d]['pnl'] += t['pnl_pct']

    for d in sorted(days.keys()):
        info = days[d]
        wr = info['wins'] / info['count'] * 100 if info['count'] > 0 else 0
        print(f"     {days_map.get(d, d)} — {info['count']:3d} lệnh, WR: {wr:5.1f}%, PnL: {info['pnl']:+.3f}%")


def print_improvements(stats: dict, trades: list, df_1m: pd.DataFrame, df_15m: pd.DataFrame):
    print(f"\n{'='*60}")
    print(f"  🔧 ĐỀ XUẤT CẢI THIỆN")
    print(f"{'='*60}")

    issues = []
    suggestions = []

    if not stats:
        print("  Không đủ dữ liệu để phân tích.")
        return

    # 1. Win Rate
    if stats['winrate'] < 40:
        issues.append(f"Win rate thấp ({stats['winrate']:.1f}%)")
        suggestions.append("Thêm bộ lọc RSI (>30 cho LONG, <70 cho SHORT) để tránh entry ngược momentum")
        suggestions.append("Thêm xác nhận volume: chỉ vào lệnh khi volume > MA(volume, 20)")
    elif stats['winrate'] < 55:
        issues.append(f"Win rate trung bình ({stats['winrate']:.1f}%)")
        suggestions.append("Cân nhắc thêm MACD histogram làm bộ lọc momentum phụ")

    # 2. R:R ratio
    if stats['avg_loss'] != 0:
        rr = abs(stats['avg_win'] / stats['avg_loss'])
        if rr < 1.5:
            issues.append(f"R:R thực tế thấp ({rr:.2f})")
            suggestions.append("Tăng tp_factor hoặc giảm sl_factor để cải thiện R:R")
            suggestions.append("Áp dụng trailing stop loss dựa trên EMA5 thay vì TP cố định")

    # 3. Drawdown
    if stats['max_drawdown'] > 5:
        issues.append(f"Max drawdown cao ({stats['max_drawdown']:.2f}%)")
        suggestions.append("Thêm cơ chế dừng bot khi drawdown > X% (circuit breaker)")
        suggestions.append("Giảm position size khi drawdown > 3%")

    # 4. Consecutive losses
    if stats['max_consec_loss'] >= 5:
        issues.append(f"Chuỗi thua liên tiếp dài ({stats['max_consec_loss']})")
        suggestions.append("Thêm logic pause bot sau 3 lệnh thua liên tiếp + tăng cooldown")

    # 5. Short vs Long imbalance
    if stats['long_count'] > 0 and stats['short_count'] > 0:
        if stats['long_winrate'] > stats['short_winrate'] + 15:
            issues.append(f"SHORT yếu hơn LONG đáng kể (LONG WR: {stats['long_winrate']:.0f}% vs SHORT WR: {stats['short_winrate']:.0f}%)")
            suggestions.append("Thắt chặt điều kiện SHORT hoặc chỉ trade LONG trong giai đoạn này")
        elif stats['short_winrate'] > stats['long_winrate'] + 15:
            issues.append(f"LONG yếu hơn SHORT đáng kể")
            suggestions.append("Thắt chặt điều kiện LONG hoặc chỉ trade SHORT")

    # 6. Trade frequency
    if stats['total'] < 10:
        issues.append(f"Quá ít giao dịch ({stats['total']}) trong 1 tháng")
        suggestions.append("Giảm min_rr_ratio xuống 1.2 hoặc nới lỏng điều kiện BB position")
        suggestions.append("Giảm cooldown xuống 30 giây")
    elif stats['total'] > 200:
        issues.append(f"Quá nhiều giao dịch ({stats['total']}) — có thể overtrading")
        suggestions.append("Tăng cooldown lên 120-300 giây")
        suggestions.append("Thêm bộ lọc BB width: chỉ vào khi BB width > percentile 30%")

    # 7. BB width analysis
    bb_widths = df_1m['bb_width'].dropna()
    if len(bb_widths) > 0:
        width_pct20 = bb_widths.quantile(0.20)
        # Check if many trades happened during squeeze
        squeeze_trades = 0
        for t in trades:
            # Find the bb_width at entry
            if 'bb_width' in t and t['bb_width'] < width_pct20:
                squeeze_trades += 1
        if squeeze_trades > total_trades * 0.3 if (total_trades := len(trades)) > 0 else False:
            issues.append(f"{squeeze_trades}/{total_trades} lệnh vào trong BB squeeze")
            suggestions.append("THÊM BỘ LỌC: Bỏ qua tín hiệu khi BB width < percentile 20%")

    # 8. Structural suggestions
    suggestions.append("Thêm chỉ báo ATR để tính SL/TP động theo biến động thực tế")
    suggestions.append("Thêm RSI (14) vào indicators.py và lọc overbought/oversold")
    suggestions.append("Thêm VWAP để xác nhận vùng giá phù hợp")
    suggestions.append("Thêm chức năng trailing SL (di chuyển SL theo EMA5 mỗi 5 phút)")
    suggestions.append("Thêm session filter: chỉ trade giờ London (14:00-22:00 UTC+7) khi vàng biến động mạnh nhất")
    suggestions.append("Thêm chỉ báo ADX (14) — chỉ vào lệnh khi ADX > 20 (xu hướng đủ mạnh)")

    # Print
    print(f"\n  ⚠️ VẤN ĐỀ PHÁT HIỆN ({len(issues)}):")
    for i, issue in enumerate(issues, 1):
        print(f"     {i}. {issue}")

    print(f"\n  💡 ĐỀ XUẤT CẢI THIỆN ({len(suggestions)}):")
    for i, sug in enumerate(suggestions, 1):
        print(f"     {i}. {sug}")

    print(f"\n  🏗️ ĐỀ XUẤT THÊM CHỈ BÁO:")
    print(f"     • RSI(14): Lọc overbought (>70) / oversold (<30)")
    print(f"     • ATR(14): Tính SL/TP động thay cho BB width cố định")
    print(f"     • MACD(12,26,9): Xác nhận momentum + divergence")
    print(f"     • ADX(14): Lọc trend strength (chỉ trade khi ADX>20)")
    print(f"     • Volume MA(20): Lọc volume xác nhận breakout")
    print(f"     • VWAP: Xác nhận fair value")


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Load config
    import json as _json
    _cfg = {}
    if os.path.exists("config.json"):
        with open("config.json", "r", encoding="utf-8") as _f:
            _cfg = _json.load(_f)

    trend_tf = _cfg.get("trend_timeframe", "1h")
    entry_tf = _cfg.get("entry_timeframe", "15m")
    symbol   = _cfg.get("symbol", "XAUT_USDT")

    print("═" * 60)
    print("  XAUT/USDT BACKTEST & ANALYSIS")
    print("  Data: 1 tháng (trừ T7/CN)")
    print(f"  Trend TF: {trend_tf} | Entry TF: {entry_tf}")
    print("═" * 60)

    api = MexcAPI(proxy=_cfg.get("proxy", ""))
    if _cfg.get("proxy"):
        print(f"   Proxy: {_cfg['proxy'][:30]}...")

    # Time range: 1 month back
    end_ts   = int(time.time())
    start_ts = end_ts - 30 * 86400

    # ─── Thử load cache trước ────────────────────────────────
    df_trend = load_cache(symbol, trend_tf)
    df_entry = load_cache(symbol, entry_tf)

    use_cache = not df_trend.empty and not df_entry.empty
    if use_cache:
        print(f"\n📦 Sử dụng cache data:")
        print(f"   {trend_tf}: {len(df_trend)} candles (cache)")
        print(f"   {entry_tf}: {len(df_entry)} candles (cache)")
    else:
        print(f"\n📡 Đang lấy data {symbol} từ API...")
        print(f"   Từ: {datetime.fromtimestamp(start_ts).strftime('%Y-%m-%d')}")
        print(f"   Đến: {datetime.fromtimestamp(end_ts).strftime('%Y-%m-%d')}")

        # Fetch trend TF data
        print(f"\n📥 Lấy data {trend_tf}...")
        df_trend = fetch_klines_batch(api, symbol, trend_tf, start_ts, end_ts)
        print(f"   → {len(df_trend)} nến {trend_tf}")

        # Fetch entry TF data
        print(f"\n📥 Lấy data {entry_tf}...")
        df_entry = fetch_klines_batch(api, symbol, entry_tf, start_ts, end_ts)
        print(f"   → {len(df_entry)} nến {entry_tf}")

        if df_entry.empty or df_trend.empty:
            print("\n❌ Không lấy được data! Kiểm tra kết nối.")
            sys.exit(1)

        # Lưu cache
        save_cache(df_trend, symbol, trend_tf)
        save_cache(df_entry, symbol, entry_tf)

    # Filter weekdays
    df_entry = filter_weekdays(df_entry)
    df_trend = filter_weekdays(df_trend)
    print(f"\n📅 Sau khi lọc T7/CN: {len(df_entry)} nến {entry_tf}, {len(df_trend)} nến {trend_tf}")

    # Run backtest
    print("\n🔄 Đang chạy backtest...")
    trades, df_entry_ind, df_trend_ind = run_backtest(
        df_entry, df_trend,
        tp_factor=_cfg.get("tp_factor", 1.0),
        sl_factor=_cfg.get("sl_factor", 0.5),
        min_rr=_cfg.get("min_rr_ratio", 1.5),
        ema_fast=_cfg.get("ema_fast", 5),
        ema_mid=_cfg.get("ema_mid", 10),
        ema_slow=_cfg.get("ema_slow", 20),
        bb_period=_cfg.get("bb_period", 20),
        bb_std=_cfg.get("bb_std", 2.0),
        cooldown_bars=_cfg.get("cooldown", 60),
        min_ema_spread=_cfg.get("min_ema_spread", 0.15),
        min_adx=_cfg.get("min_adx", 20),
        use_macd_filter=_cfg.get("use_macd_filter", True),
        use_willr_filter=_cfg.get("use_willr_filter", True),
        willr_low=_cfg.get("willr_low", -85),
        willr_high=_cfg.get("willr_high", -15),
        use_atr_filter=_cfg.get("use_atr_filter", True),
        use_rsi5_filter=_cfg.get("use_rsi5_filter", True),
        rsi5_long_min=_cfg.get("rsi5_long_min", 55),
        rsi5_short_max=_cfg.get("rsi5_short_max", 45),
        min_atr_pct=_cfg.get("min_atr_pct", 0.03),
        min_confluence=_cfg.get("min_confluence", 3),
        use_stoch_filter=_cfg.get("use_stoch_filter", True),
        use_session_filter=_cfg.get("use_session_filter", False),
        skip_hours=_cfg.get("skip_hours", []),
        use_trend_exit=_cfg.get("use_trend_exit", False),
        use_hmm_regime=_cfg.get("use_hmm_regime", False),
        hmm_n_states=_cfg.get("hmm_n_states", 3),
        hmm_lookback=_cfg.get("hmm_lookback", 500),
        hmm_retrain_bars=_cfg.get("hmm_retrain_bars", 100),
        hmm_allow_volatile=_cfg.get("hmm_allow_volatile", False),
        use_ob_os_blocker=_cfg.get("use_ob_os_blocker", False),
        ob_rsi14_threshold=_cfg.get("ob_rsi14_threshold", 85),
        os_rsi14_threshold=_cfg.get("os_rsi14_threshold", 15),
        ob_stoch_threshold=_cfg.get("ob_stoch_threshold", 80),
        os_stoch_threshold=_cfg.get("os_stoch_threshold", 20),
        min_bb_width=_cfg.get("min_bb_width", 0),
        use_ema5_direction=_cfg.get("use_ema5_direction", False),
    )

    # Analysis
    stats = analyze_trades(trades)
    analyze_indicators(df_entry_ind, df_trend_ind, entry_tf=entry_tf, trend_tf=trend_tf)
    print_report(trades, stats)
    print_improvements(stats, trades, df_entry_ind, df_trend_ind)

    print(f"\n{'='*60}")
    print(f"  ✅ PHÂN TÍCH HOÀN TẤT")
    print(f"{'='*60}")
