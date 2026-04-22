"""
Test script: Mở lệnh LONG trên MEXC, đặt TP/SL, sau 3s đóng 1/2, sau 3s nữa đóng nốt.
"""
import json
import time
import math

from mexc_api import MexcAPI

CONFIG_PATH = "config.json"

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    cfg = load_config()
    api = MexcAPI(u_id=cfg["u_id"], proxy=cfg.get("proxy", ""))
    symbol = cfg["symbol"]
    leverage = cfg["leverage"]
    open_type = 1 if cfg.get("margin_type") == "isolated" else 2
    usdt_size = cfg["position_size_usdt"]

    # ── 1. Test kết nối ──
    print("=" * 60)
    print("TEST TRADE SCRIPT")
    print("=" * 60)

    if not api.test_connection():
        print("[ERROR] Không kết nối được MEXC!")
        return

    if not api.test_auth():
        print("[ERROR] Xác thực thất bại! Kiểm tra u_id.")
        return

    balance = api.get_balance()
    print(f"[OK] Kết nối OK | Balance: ${balance:.2f}")

    # ── 2. Lấy giá hiện tại & contract info ──
    ticker = api.get_ticker(symbol)
    if not ticker:
        print(f"[ERROR] Không lấy được giá {symbol}")
        return

    price = float(ticker.get("lastPrice", 0) or ticker.get("last", 0))
    print(f"[INFO] Giá hiện tại {symbol}: ${price:.2f}")

    detail = api.get_contract_detail(symbol)
    contract_size = float(detail.get("contractSize", 1))
    vol_unit = float(detail.get("volUnit", 1))
    price_unit = float(detail.get("priceUnit", 0.01))

    print(f"[INFO] Contract: size={contract_size}, volUnit={vol_unit}, priceUnit={price_unit}")

    # ── 3. Tính volume ──
    raw_vol = (usdt_size * leverage) / (price * contract_size)
    if vol_unit > 0:
        vol = max(vol_unit, round(raw_vol / vol_unit) * vol_unit)
    else:
        vol = max(1, int(raw_vol))

    # Đảm bảo vol chia được thành 2 nửa
    half_vol = vol / 2
    if vol_unit > 0:
        half_vol = max(vol_unit, round(half_vol / vol_unit) * vol_unit)
    # Đảm bảo tổng 2 nửa = vol gốc
    other_half = vol - half_vol
    if other_half < vol_unit:
        # Vol quá nhỏ, tăng lên gấp đôi
        vol = vol_unit * 2
        half_vol = vol_unit
        other_half = vol_unit

    vol_str = str(int(vol)) if vol == int(vol) else str(vol)
    half_str = str(int(half_vol)) if half_vol == int(half_vol) else str(half_vol)
    other_str = str(int(other_half)) if other_half == int(other_half) else str(other_half)

    print(f"[INFO] Volume: {vol_str} (nửa 1: {half_str}, nửa 2: {other_str})")

    # ── 4. Tính TP/SL ──
    tp_pct = 0.3  # +0.3% TP
    sl_pct = 0.2  # -0.2% SL

    tp_price = round(round((price * (1 + tp_pct / 100)) / price_unit) * price_unit, 8)
    sl_price = round(round((price * (1 - sl_pct / 100)) / price_unit) * price_unit, 8)

    print(f"[INFO] TP: ${tp_price:.2f} (+{tp_pct}%) | SL: ${sl_price:.2f} (-{sl_pct}%)")

    # ── 5. Set leverage & mở LONG ──
    print(f"\n{'─' * 60}")
    print(f"[STEP 1] Set leverage {leverage}x & Mở LONG {vol_str} lot...")
    api.set_leverage(symbol, leverage, open_type)

    result = api.open_long(symbol, vol_str, leverage, open_type)
    if not result.get("success"):
        print(f"[ERROR] Mở lệnh thất bại: {result.get('message', result)}")
        return

    print(f"[SUCCESS] Đã mở LONG {vol_str} lot tại ~${price:.2f}")

    # ── 6. Đặt TP/SL ──
    print(f"\n[STEP 2] Đặt TP/SL...")
    tpsl = api.place_tp_sl(symbol, vol_str, tp_price, sl_price, leverage, "LONG", open_type)

    tp_ok = tpsl.get("tp", {}).get("success", False) if tpsl.get("tp") else False
    sl_ok = tpsl.get("sl", {}).get("success", False) if tpsl.get("sl") else False
    print(f"  TP: {'OK' if tp_ok else 'FAIL - ' + str(tpsl.get('tp', {}).get('message', ''))}")
    print(f"  SL: {'OK' if sl_ok else 'FAIL - ' + str(tpsl.get('sl', {}).get('message', ''))}")

    # ── 7. Đợi 3s → Hủy trigger orders → Đóng nửa 1 ──
    print(f"\n[STEP 3] Đợi 3 giây...")
    time.sleep(3)

    print(f"[STEP 3] Hủy tất cả TP/SL triggers...")
    api.cancel_all_trigger_orders(symbol)

    print(f"[STEP 3] Đóng nửa 1: {half_str} lot...")
    close1 = api.close_long(symbol, half_str, leverage, open_type)
    if close1.get("success"):
        print(f"[SUCCESS] Đã đóng {half_str} lot (nửa 1)")
    else:
        print(f"[ERROR] Đóng nửa 1 thất bại: {close1.get('message', close1)}")

    # ── 8. Đợi thêm 3s → Đóng nốt ──
    print(f"\n[STEP 4] Đợi thêm 3 giây...")
    time.sleep(3)

    print(f"[STEP 4] Đóng nốt: {other_str} lot...")
    close2 = api.close_long(symbol, other_str, leverage, open_type)
    if close2.get("success"):
        print(f"[SUCCESS] Đã đóng {other_str} lot (nửa 2)")
    else:
        print(f"[ERROR] Đóng nốt thất bại: {close2.get('message', close2)}")

    # ── 9. Kiểm tra vị thế còn lại ──
    print(f"\n{'─' * 60}")
    positions = api.get_positions()
    active = [p for p in positions if p.get("symbol") == symbol]
    if active:
        print(f"[WARN] Còn {len(active)} vị thế mở!")
        for p in active:
            print(f"  Side: {p.get('positionType')} | Vol: {p.get('holdVol')} | PnL: {p.get('unrealised')}")
    else:
        print("[OK] Đã đóng hết vị thế.")

    new_balance = api.get_balance()
    pnl = new_balance - balance
    print(f"[INFO] Balance: ${balance:.2f} → ${new_balance:.2f} (PnL: {'+' if pnl >= 0 else ''}{pnl:.4f} USDT)")
    print("=" * 60)
    print("DONE!")

if __name__ == "__main__":
    main()
