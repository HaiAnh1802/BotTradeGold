"""
Technical Indicators: EMA, Bollinger Bands, MACD, ADX, RSI, Candle Patterns
"""

import pandas as pd
import numpy as np


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def calculate_bollinger_bands(series: pd.Series, period: int = 20, std_dev: float = 2.0):
    middle = series.rolling(window=period).mean()
    rolling_std = series.rolling(window=period).std()
    upper = middle + rolling_std * std_dev
    lower = middle - rolling_std * std_dev
    return upper, middle, lower


def calculate_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD (Moving Average Convergence Divergence)."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calculate_adx(df: pd.DataFrame, period: int = 14):
    """ADX (Average Directional Index) — đo sức mạnh trend."""
    high = df['high']
    low = df['low']
    close = df['close']

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

    return adx, plus_di, minus_di


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI (Relative Strength Index)."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Williams %R — oscillator (-100 to 0). Hiệu quả cho gold filter."""
    high_period = df['high'].rolling(period).max()
    low_period = df['low'].rolling(period).min()
    wr = -100 * (high_period - df['close']) / (high_period - low_period).replace(0, np.nan)
    return wr


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR (Average True Range) as percentage of close."""
    tr1 = df['high'] - df['low']
    tr2 = (df['high'] - df['close'].shift(1)).abs()
    tr3 = (df['low'] - df['close'].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return atr / df['close'] * 100  # ATR as % of price


def calculate_stochastic(df: pd.DataFrame, k_period: int = 14, k_smooth: int = 3,
                         d_smooth: int = 3):
    """Stochastic Oscillator — K/D alignment filter cho gold."""
    lo = df['low'].rolling(k_period).min()
    hi = df['high'].rolling(k_period).max()
    raw_k = 100 * (df['close'] - lo) / (hi - lo).replace(0, np.nan)
    stoch_k = raw_k.rolling(k_smooth).mean()
    stoch_d = stoch_k.rolling(d_smooth).mean()
    return stoch_k, stoch_d


def detect_pin_bar(df: pd.DataFrame) -> pd.Series:
    """Phát hiện Pin Bar (nến có bóng dài, thân nhỏ).
    +1 = bullish pin bar (bóng dưới dài), -1 = bearish pin bar (bóng trên dài), 0 = không.
    """
    body = (df['close'] - df['open']).abs()
    full_range = df['high'] - df['low']
    upper_shadow = df['high'] - df[['close', 'open']].max(axis=1)
    lower_shadow = df[['close', 'open']].min(axis=1) - df['low']

    safe_range = full_range.replace(0, np.nan)
    body_ratio = body / safe_range

    result = pd.Series(0, index=df.index)
    # Bullish pin bar: bóng dưới >= 60% range, thân <= 30% range
    result[(lower_shadow / safe_range >= 0.6) & (body_ratio <= 0.3)] = 1
    # Bearish pin bar: bóng trên >= 60% range, thân <= 30% range
    result[(upper_shadow / safe_range >= 0.6) & (body_ratio <= 0.3)] = -1
    return result


def detect_engulfing(df: pd.DataFrame) -> pd.Series:
    """Phát hiện Engulfing pattern.
    +1 = bullish engulfing, -1 = bearish engulfing, 0 = không.
    """
    result = pd.Series(0, index=df.index)
    for i in range(1, len(df)):
        prev_open = df.iloc[i-1]['open']
        prev_close = df.iloc[i-1]['close']
        curr_open = df.iloc[i]['open']
        curr_close = df.iloc[i]['close']

        prev_body = abs(prev_close - prev_open)
        curr_body = abs(curr_close - curr_open)

        if curr_body < prev_body * 1.2:  # Nến hiện tại phải lớn hơn đáng kể
            continue

        # Bullish engulfing: prev đỏ, curr xanh, curr bao trùm prev
        if prev_close < prev_open and curr_close > curr_open:
            if curr_open <= prev_close and curr_close >= prev_open:
                result.iloc[i] = 1

        # Bearish engulfing: prev xanh, curr đỏ, curr bao trùm prev
        elif prev_close > prev_open and curr_close < curr_open:
            if curr_open >= prev_close and curr_close <= prev_open:
                result.iloc[i] = -1

    return result


def add_indicators(df: pd.DataFrame, ema_fast=5, ema_mid=10, ema_slow=20,
                   bb_period=20, bb_std=2.0) -> pd.DataFrame:
    df = df.copy()
    df['ema_fast'] = calculate_ema(df['close'], ema_fast)
    df['ema_mid'] = calculate_ema(df['close'], ema_mid)
    df['ema_slow'] = calculate_ema(df['close'], ema_slow)
    df['bb_upper'], df['bb_middle'], df['bb_lower'] = calculate_bollinger_bands(
        df['close'], bb_period, bb_std
    )
    df['bb_width'] = df['bb_upper'] - df['bb_lower']
    # MACD (12, 26, 9)
    df['macd'], df['macd_signal'], df['macd_hist'] = calculate_macd(df['close'])
    # ADX (14)
    df['adx'], df['plus_di'], df['minus_di'] = calculate_adx(df, 14)
    # RSI (14)
    df['rsi'] = calculate_rsi(df['close'], 14)
    # RSI (5) — hiệu quả nhất cho gold 1m
    df['rsi5'] = calculate_rsi(df['close'], 5)
    # Volume MA (20)
    df['vol_ma'] = df['volume'].rolling(window=20).mean()
    # Candle patterns
    df['pin_bar'] = detect_pin_bar(df)
    df['engulfing'] = detect_engulfing(df)
    # Williams %R (14) — gold filter, WR=58.8%, PF=1.70
    df['willr'] = calculate_williams_r(df, 14)
    # ATR % (14) — volatility filter, WR=58.1%
    df['atr_pct'] = calculate_atr(df, 14)
    # Stochastic K/D (14,3,3) — alignment filter, WR=64.2%
    df['stoch_k'], df['stoch_d'] = calculate_stochastic(df, 14, 3, 3)
    return df
