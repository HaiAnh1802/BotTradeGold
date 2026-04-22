import json
from mexc_api import MexcAPI
from indicators import add_indicators
import pandas as pd

with open('config.json', encoding='utf-8') as f:
    cfg = json.load(f)

api = MexcAPI(u_id=cfg.get('u_id',''), proxy=cfg.get('proxy',''))
raw = api.get_klines(cfg['symbol'], '1m', 30)

print(f"raw type: {type(raw)}, keys: {raw.keys() if isinstance(raw, dict) else 'N/A'}")
if isinstance(raw, dict) and 'time' in raw:
    df = pd.DataFrame({
        'time': raw['time'],
        'open': [float(x) for x in raw['open']],
        'high': [float(x) for x in raw['high']],
        'low': [float(x) for x in raw['low']],
        'close': [float(x) for x in raw['close']],
        'volume': [float(x) for x in raw['vol']]
    })
    df = add_indicators(df, ema_fast=5, ema_mid=10, ema_slow=20, bb_period=20, bb_std=2)
    last = df.iloc[-1]
    rsi5 = last.get('rsi5', float('nan'))
    print(f"RSI5 = {rsi5:.2f}")
    print(f"Price = {last['close']:.2f}")
