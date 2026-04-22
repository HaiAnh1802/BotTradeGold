"""Emergency: Close phantom SHORT position and cancel all triggers."""
from mexc_api import MexcAPI
import json

cfg = json.load(open('config.json', encoding='utf-8'))
api = MexcAPI(cfg['u_id'], cfg.get('proxy', ''))
symbol = cfg['symbol']
leverage = cfg['leverage']
open_type = 2 if cfg.get('margin_type') == 'cross' else 1

# 1. Cancel ALL trigger orders first
print("1. Canceling all trigger orders...")
try:
    result = api.cancel_all_trigger_orders(symbol)
    print(f"   Result: {result}")
except Exception as e:
    print(f"   Error: {e}")

# 2. Close SHORT position
print("\n2. Closing SHORT position (52 vol)...")
try:
    result = api.close_short(symbol, "52", leverage, open_type)
    print(f"   Result: {result}")
except Exception as e:
    print(f"   Error: {e}")

# 3. Verify
print("\n3. Verifying...")
positions = api.get_positions()
has_pos = False
for p in positions:
    if p.get('symbol') == symbol:
        side = "LONG" if p.get("positionType") == 1 else "SHORT"
        print(f"   Still has: {side} {p.get('holdVol')} vol at {p.get('openAvgPrice')}")
        has_pos = True
if not has_pos:
    print("   OK - No more positions")

triggers = api.get_trigger_orders(symbol)
active = [t for t in (triggers or []) if t.get('state') == 1]
if active:
    print(f"   WARNING: {len(active)} active triggers remaining!")
else:
    print("   OK - No active triggers")
