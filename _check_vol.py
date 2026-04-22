import json
from mexc_api import MexcAPI

cfg = json.load(open('config.json', encoding='utf-8'))
api = MexcAPI(u_id=cfg.get('u_id', ''), proxy=cfg.get('proxy', ''))
sym = cfg.get('symbol', 'XAUT_USDT')

print('=== POSITIONS (RAW) ===')
total_hold = 0
for p in api.get_positions():
    if p.get('symbol') == sym:
        print(f"  positionType={p.get('positionType')} holdVol={p.get('holdVol')} openAvg={p.get('holdAvgPrice')} lev={p.get('leverage')}")
        total_hold += float(p.get('holdVol', 0))

print('\n=== ACTIVE TRIGGERS (RAW) ===')
for t in api.get_trigger_orders(sym):
    if t.get('state') == 1 and t.get('symbol') == sym:
        print(f"  side={t.get('side')} triggerType={t.get('triggerType')} triggerPrice={t.get('triggerPrice')} vol={t.get('vol')} reduceOnly={t.get('reduceOnly')}")
