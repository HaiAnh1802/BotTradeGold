from mexc_api import MexcAPI
import json

cfg = json.load(open('config.json', encoding='utf-8'))
api = MexcAPI(cfg['u_id'], cfg.get('proxy', ''))

positions = api.get_positions()
print('=== POSITIONS ===')
for p in positions:
    if p.get('symbol') == 'XAUT_USDT':
        side = "LONG" if p.get("positionType") == 1 else "SHORT"
        print(f'  Side: {side}')
        print(f'  holdVol: {p.get("holdVol")}')
        print(f'  openAvgPrice: {p.get("openAvgPrice")}')
        print(f'  state: {p.get("state")}')
        print(f'  Full: {p}')

if not any(p.get('symbol') == 'XAUT_USDT' for p in positions):
    print('  No XAUT_USDT position')

print()
triggers = api.get_trigger_orders('XAUT_USDT')
print('=== TRIGGER ORDERS ===')
if triggers:
    for t in triggers:
        print(f'  {t}')
else:
    print('  None')
