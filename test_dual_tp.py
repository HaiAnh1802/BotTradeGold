"""
Test script: Kiểm thử toàn bộ flow Dual TP logic mới.

Flow:
  1. Mở LONG (full vol)
  2. place_dual_tp_sl → TP1(half, 50% khoảng), TP2(half, full TP), SL(full vol)
  3. [Simulate TP1 hit]: cancel ALL triggers + đóng half_vol bằng market
  4. Bot logic: phát hiện holdVol giảm → cancel → đặt lại TP2 + SL breakeven (entry price)
  5. [Simulate TP2 / exit]: cancel ALL triggers + đóng half_vol còn lại
  6. Kiểm tra vị thế = 0 | balance
"""

import json
import time

from mexc_api import MexcAPI

CONFIG_PATH = "config.json"

SEP  = "=" * 65
DASH = "─" * 65

def step(n, msg):
    print(f"\n{DASH}")
    print(f"[STEP {n}] {msg}")

def ok(msg):   print(f"  [OK]   {msg}")
def err(msg):  print(f"  [ERR]  {msg}")
def info(msg): print(f"  [INFO] {msg}")
def warn(msg): print(f"  [WARN] {msg}")

def main():
    cfg = json.load(open(CONFIG_PATH, encoding="utf-8"))
    api = MexcAPI(u_id=cfg["u_id"], proxy=cfg.get("proxy", ""))

    symbol    = cfg["symbol"]
    leverage  = cfg["leverage"]
    open_type = 1 if cfg.get("margin_type") == "isolated" else 2
    usdt_size = cfg["position_size_usdt"]

    print(SEP)
    print("DUAL TP LOGIC — INTEGRATION TEST")
    print(SEP)

    # ── 0. Kết nối ──────────────────────────────────────────────────────
    step(0, "Kiểm tra kết nối & xác thực")
    if not api.test_connection():
        err("Không kết nối được MEXC!"); return
    if not api.test_auth():
        err("Xác thực thất bại! Kiểm tra u_id."); return

    balance_start = api.get_balance()
    ok(f"Kết nối OK | Balance: ${balance_start:.4f}")

    # ── 1. Lấy giá & contract info ──────────────────────────────────────
    step(1, "Lấy giá hiện tại & contract detail")
    ticker = api.get_ticker(symbol)
    if not ticker:
        err(f"Không lấy được giá {symbol}"); return

    price = float(ticker.get("lastPrice", 0) or ticker.get("last", 0))
    info(f"Giá {symbol}: ${price:.2f}")

    detail = api.get_contract_detail(symbol)
    contract_size = float(detail.get("contractSize", 1))
    vol_unit      = float(detail.get("volUnit", 1))
    price_unit    = float(detail.get("priceUnit", 0.01))
    info(f"Contract: size={contract_size}, volUnit={vol_unit}, priceUnit={price_unit}")

    # ── 2. Tính volume (giống bot_engine.calculate_volume) ──────────────
    step(2, "Tính volume & chia đôi")
    raw_vol = (usdt_size * leverage) / (price * contract_size)
    if vol_unit > 0:
        vol = max(vol_unit, round(raw_vol / vol_unit) * vol_unit)
    else:
        vol = max(1, int(raw_vol))

    half_vol   = max(vol_unit, round(vol / 2 / vol_unit) * vol_unit)
    other_half = vol - half_vol
    if other_half < vol_unit:
        vol        = vol_unit * 2
        half_vol   = vol_unit
        other_half = vol_unit

    vol_str    = str(int(vol))   if vol        == int(vol)        else str(vol)
    half_str   = str(int(half_vol))   if half_vol   == int(half_vol)   else str(half_vol)
    other_str  = str(int(other_half)) if other_half == int(other_half) else str(other_half)
    info(f"full={vol_str} | half={half_str} | other={other_str}")

    # ── 3. Tính giá TP/SL ───────────────────────────────────────────────
    step(3, "Tính TP1 / TP2 / SL")
    tp_pct = 0.3   # +0.3%
    sl_pct = 0.2   # -0.2%

    def rnd(p):
        return round(round(p / price_unit) * price_unit, 8)

    tp2   = rnd(price * (1 + tp_pct / 100))
    sl    = rnd(price * (1 - sl_pct / 100))
    tp1   = rnd(price + (tp2 - price) * 0.5)   # 50% khoảng

    info(f"Entry ≈ ${price:.2f}")
    info(f"TP1   = ${tp1:.2f}  (50% khoảng → half_vol={half_str})")
    info(f"TP2   = ${tp2:.2f}  (full TP   → half_vol={half_str})")
    info(f"SL    = ${sl:.2f}  (full_vol={vol_str})")

    # ── 4. Set leverage & mở LONG ───────────────────────────────────────
    step(4, f"Set leverage {leverage}x & mở LONG {vol_str} lot")
    api.set_leverage(symbol, leverage, open_type)

    res = api.open_long(symbol, vol_str, leverage, open_type)
    if not res.get("success"):
        err(f"Mở lệnh thất bại: {res.get('message', res)}"); return
    ok(f"Đã mở LONG {vol_str} lot tại ~${price:.2f}")

    time.sleep(1)   # đợi exchange xử lý

    # Xác nhận vị thế tồn tại
    positions = api.get_positions()
    pos = next((p for p in positions if p.get("symbol") == symbol), None)
    if not pos:
        err("Không tìm thấy vị thế sau khi mở!"); return
    actual_vol = float(pos.get("holdVol", 0))
    actual_entry = float(pos.get("openAvgPrice", price))
    ok(f"Vị thế hiện tại: holdVol={actual_vol}, entry={actual_entry:.2f}")

    # ── 5. place_dual_tp_sl ─────────────────────────────────────────────
    step(5, "Đặt Dual TP/SL (3 trigger orders)")
    tpsl = api.place_dual_tp_sl(
        symbol, half_str, vol_str, tp1, tp2, sl,
        leverage, "LONG", open_type
    )
    tp1_ok = tpsl.get("tp1", {}).get("success", False) if tpsl.get("tp1") else False
    tp2_ok = tpsl.get("tp2", {}).get("success", False) if tpsl.get("tp2") else False
    sl_ok  = tpsl.get("sl",  {}).get("success", False) if tpsl.get("sl")  else False

    info(f"TP1 ({half_str} lot @ {tp1}): {'OK' if tp1_ok else 'FAIL — ' + str(tpsl.get('tp1',{}).get('message',''))}")
    info(f"TP2 ({half_str} lot @ {tp2}): {'OK' if tp2_ok else 'FAIL — ' + str(tpsl.get('tp2',{}).get('message',''))}")
    info(f"SL  ({vol_str} lot @ {sl}):  {'OK' if sl_ok  else 'FAIL — ' + str(tpsl.get('sl', {}).get('message',''))}")

    if not (tp1_ok and tp2_ok and sl_ok):
        warn("Một số trigger đặt thất bại — kiểm tra kết quả bên dưới...")

    # Đếm trigger orders
    triggers = api.get_trigger_orders(symbol)
    info(f"Số trigger orders hiện tại: {len(triggers)}")
    for t in triggers:
        side_map = {1: "OpenLong", 2: "OpenShort", 3: "CloseLong", 4: "CloseShort"}
        ttype_map = {1: "≥(TP)", 2: "≤(SL)"}
        info(f"  ID={t.get('orderId')} | side={side_map.get(t.get('side',''), t.get('side'))} "
             f"| vol={t.get('vol')} | trigger={t.get('triggerPrice')} | type={ttype_map.get(t.get('triggerType',''), t.get('triggerType'))}")

    # ── 6. Simulate TP1 hit ─────────────────────────────────────────────
    step(6, f"[SIM] Giả lập TP1 khớp: chờ 4s → hủy ALL triggers → đóng {half_str} lot")
    print("  ... đợi 4 giây ...")
    time.sleep(4)

    api.cancel_all_trigger_orders(symbol)
    ok("Đã hủy tất cả trigger orders (giả lập exchange đóng TP1)")

    close1 = api.close_long(symbol, half_str, leverage, open_type)
    if close1.get("success"):
        ok(f"Đã đóng {half_str} lot (nửa 1 — giả lập TP1 khớp)")
    else:
        err(f"Đóng nửa 1 thất bại: {close1.get('message', close1)}")

    time.sleep(1)

    # ── 7. Bot logic: phát hiện holdVol drop ────────────────────────────
    step(7, "Bot logic — phát hiện holdVol giảm → đặt lại TP2 + SL breakeven")

    positions = api.get_positions()
    pos = next((p for p in positions if p.get("symbol") == symbol), None)
    if not pos:
        err("Không còn vị thế — TP đã đóng hết hoặc lỗi!")
    else:
        hold_vol = float(pos.get("holdVol", 0))
        info(f"holdVol sau TP1 hit: {hold_vol} (kỳ vọng ≈ {half_str})")

        detected = hold_vol <= float(half_str) + vol_unit
        if detected:
            ok(f"TP1 hit DETECTED: holdVol={hold_vol} ≤ half={half_str} + margin={vol_unit}")
        else:
            warn(f"Không phát hiện TP1 hit: holdVol={hold_vol} > half={half_str} + margin={vol_unit}")

        # Đặt lại TP2 + SL tại entry (breakeven)
        breakeven_sl = rnd(actual_entry)
        new_tp       = rnd(tp2)
        info(f"Đặt lại: TP2={new_tp} | SL breakeven={breakeven_sl} | vol={half_str}")

        tp_ok2 = False
        sl_ok2 = False
        for attempt in range(2):
            if attempt > 0:
                warn(f"Retry lần {attempt + 1}...")
                time.sleep(1)
            tpsl2 = api.place_tp_sl(symbol, half_str, new_tp, breakeven_sl, leverage, "LONG", open_type)
            if not tp_ok2:
                tp_ok2 = tpsl2.get("tp", {}).get("success", False) if tpsl2.get("tp") else False
            if not sl_ok2:
                sl_ok2 = tpsl2.get("sl", {}).get("success", False) if tpsl2.get("sl") else False
            if tp_ok2 and sl_ok2:
                break

        if tp_ok2 and sl_ok2:
            ok(f"TP2 + SL mới đặt thành công")
        else:
            err(f"TP2/SL mới fail (TP:{tp_ok2} SL:{sl_ok2}) → sẽ đóng bảo vệ!")

        triggers2 = api.get_trigger_orders(symbol)
        info(f"Triggers sau khi re-place: {len(triggers2)}")
        for t in triggers2:
            info(f"  ID={t.get('orderId')} | vol={t.get('vol')} | trigger={t.get('triggerPrice')}")

    # ── 8. Simulate exit (TP2 hoặc đóng thủ công) ──────────────────────
    step(8, f"[SIM] Giả lập exit: chờ 4s → hủy triggers → đóng {half_str} lot còn lại")
    print("  ... đợi 4 giây ...")
    time.sleep(4)

    api.cancel_all_trigger_orders(symbol)
    ok("Đã hủy tất cả trigger orders (cleanup)")

    close2 = api.close_long(symbol, half_str, leverage, open_type)
    if close2.get("success"):
        ok(f"Đã đóng {half_str} lot còn lại")
    else:
        err(f"Đóng nửa 2 thất bại: {close2.get('message', close2)}")

    time.sleep(1)

    # ── 9. Kết quả ──────────────────────────────────────────────────────
    step(9, "Kết quả cuối")
    positions = api.get_positions()
    active = [p for p in positions if p.get("symbol") == symbol]
    if active:
        warn(f"Còn {len(active)} vị thế mở — chưa đóng hết!")
        for p in active:
            side = "LONG" if p.get("positionType") == 1 else "SHORT"
            info(f"  {side} | holdVol={p.get('holdVol')} | PnL={p.get('unrealised')}")
    else:
        ok("Đã đóng hết vị thế.")

    triggers_remain = api.get_trigger_orders(symbol)
    if triggers_remain:
        warn(f"Còn {len(triggers_remain)} trigger orders sót — cần cancel thủ công!")
        for t in triggers_remain:
            info(f"  ID={t.get('orderId')} | vol={t.get('vol')} | trigger={t.get('triggerPrice')}")
    else:
        ok("Không còn trigger orders sót.")

    balance_end = api.get_balance()
    pnl = balance_end - balance_start
    print(f"\n{SEP}")
    print(f"Balance: ${balance_start:.4f} → ${balance_end:.4f}")
    print(f"PnL:     {'+' if pnl >= 0 else ''}{pnl:.4f} USDT (fees only nếu không có chênh lệch giá)")
    print(SEP)
    print("TEST DONE!")

if __name__ == "__main__":
    main()
