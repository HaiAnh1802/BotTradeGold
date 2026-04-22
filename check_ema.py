import json, sys
sys.stdout.reconfigure(encoding='utf-8')
from mexc_api import MexcAPI
from indicators import add_indicators
from strategy import detect_trend
from datetime import datetime
import pandas as pd

cfg = json.load(open('config.json', 'r', encoding='utf-8'))
api = MexcAPI(u_id=cfg['u_id'], proxy=cfg['proxy'])
raw = api.get_klines('XAUT_USDT', '15m', 50)

times = raw.get('time', [])
df = pd.DataFrame({
    'time': times,
    'open': [float(x) for x in raw['open']],
    'high': [float(x) for x in raw['high']],
    'low': [float(x) for x in raw['low']],
    'close': [float(x) for x in raw['close']],
    'volume': [float(x) for x in raw['vol']]
})
df = df.sort_values('time').reset_index(drop=True)
df = add_indicators(df, ema_fast=5, ema_mid=10, ema_slow=20, bb_period=20, bb_std=2)

print("=" * 100)
print("  15m EMA CHECK — Các nến gần đây")
print("=" * 100)

for i in range(len(df)):
    row = df.iloc[i]
    t = datetime.fromtimestamp(row['time'])
    if t.hour < 15:
        continue

    spread = abs(row['ema_fast'] - row['ema_slow'])
    bb_w = row.get('bb_upper', 0) - row.get('bb_lower', 0)
    ratio = spread / bb_w if bb_w > 0 else 0

    if row['ema_fast'] > row['ema_mid'] > row['ema_slow']:
        order = 'BULLISH (5>10>20)'
    elif row['ema_fast'] < row['ema_mid'] < row['ema_slow']:
        order = 'BEARISH (5<10<20)'
    else:
        order = 'MIXED (ko xếp hàng)'

    # Check trend as bot would see it (using completed candles up to this bar)
    window = df.iloc[:i+1]
    trend = detect_trend(window, min_ema_spread=0.15, min_adx=20)

    gap_5_10 = row['ema_fast'] - row['ema_mid']
    gap_10_20 = row['ema_mid'] - row['ema_slow']

    marker = " <<<" if t.hour == 17 and t.minute == 0 else ""
    print(f"  {t.strftime('%H:%M')} | Close={row['close']:.2f} | "
          f"EMA5={row['ema_fast']:.2f} EMA10={row['ema_mid']:.2f} EMA20={row['ema_slow']:.2f} | "
          f"Gap 5-10={gap_5_10:+.2f} | Gap 10-20={gap_10_20:+.2f} | "
          f"Spread/BB={ratio:.3f} (min=0.15) | ADX={row.get('adx',0):.1f} | "
          f"{order} → Trend={trend}{marker}")
