"""
MEXC Futures API Client
Supports Public API and Secret API (u_id cookie authentication)
"""

import hashlib
import json
import time
import requests

try:
    from curl_cffi import requests as cffi_requests
    HAS_CFFI = True
except ImportError:
    HAS_CFFI = False


class MexcAPI:
    PUBLIC_BASE = "https://contract.mexc.com"
    SECRET_BASE = "https://futures.mexc.com/api/v1"

    INTERVALS = {
        "1m": "Min1", "5m": "Min5", "15m": "Min15", "30m": "Min30",
        "1h": "Min60", "4h": "Hour4", "8h": "Hour8", "1d": "Day1",
        "1w": "Week1", "1M": "Month1"
    }

    INTERVAL_SECONDS = {
        "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
        "1h": 3600, "4h": 14400, "8h": 28800, "1d": 86400,
        "1w": 604800, "1M": 2592000
    }

    def __init__(self, u_id: str = "", proxy: str = ""):
        self.u_id = u_id
        self.proxy = proxy
        self.session = requests.Session()
        self.session.timeout = 15
        if proxy:
            self.session.proxies = {"http": proxy, "https": proxy}

    # ─── Signature ───────────────────────────────────────────

    def _sign(self, timestamp: str, payload: dict) -> str:
        g = hashlib.md5((self.u_id + timestamp).encode()).hexdigest()[7:]
        payload_json = json.dumps(payload, separators=(',', ':'))
        return hashlib.md5((timestamp + payload_json + g).encode()).hexdigest()

    def _headers(self, timestamp: str, signature: str) -> dict:
        return {
            "accept": "*/*",
            "authorization": self.u_id,
            "content-type": "application/json",
            "x-mxc-nonce": timestamp,
            "x-mxc-sign": signature,
            "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "origin": "https://futures.mexc.com",
            "referer": "https://futures.mexc.com/"
        }

    def _private_request(self, method: str, endpoint: str, payload: dict = None, params: dict = None) -> dict:
        timestamp = str(int(time.time() * 1000))
        if payload is None:
            payload = {}

        signature = self._sign(timestamp, payload)
        headers = self._headers(timestamp, signature)
        url = f"{self.SECRET_BASE}{endpoint}"

        # Serialize body exactly as signed (compact JSON, no spaces)
        body = json.dumps(payload, separators=(',', ':')) if payload else '{}'

        try:
            if HAS_CFFI:
                proxies = {"https": self.proxy, "http": self.proxy} if self.proxy else None
                if method == "GET":
                    resp = cffi_requests.get(url, headers=headers, params=params,
                                             impersonate="chrome", proxies=proxies, timeout=15)
                else:
                    resp = cffi_requests.post(url, headers=headers, data=body,
                                              impersonate="chrome", proxies=proxies, timeout=15)
            else:
                if method == "GET":
                    resp = self.session.get(url, headers=headers, params=params)
                else:
                    resp = self.session.post(url, headers=headers, data=body)
            return resp.json()
        except Exception as e:
            return {"success": False, "code": -1, "message": str(e)}

    # ─── Public API ──────────────────────────────────────────

    def get_klines(self, symbol: str, interval: str, limit: int = 100) -> dict:
        mexc_interval = self.INTERVALS.get(interval, interval)
        end = int(time.time())
        start = end - self.INTERVAL_SECONDS.get(interval, 60) * limit

        url = f"{self.PUBLIC_BASE}/api/v1/contract/kline/{symbol}"
        params = {"interval": mexc_interval, "start": start, "end": end}

        try:
            resp = self.session.get(url, params=params, timeout=15)
            data = resp.json()
            if data.get("success") and data.get("data"):
                return data["data"]
        except Exception as e:
            print(f"[ERROR] get_klines: {e}")
        return {}

    def get_ticker(self, symbol: str) -> dict:
        url = f"{self.PUBLIC_BASE}/api/v1/contract/ticker?symbol={symbol}"
        try:
            resp = self.session.get(url, timeout=10)
            data = resp.json()
            if data.get("success") and data.get("data"):
                return data["data"]
        except:
            pass
        return {}

    def get_contract_detail(self, symbol: str) -> dict:
        url = f"{self.PUBLIC_BASE}/api/v1/contract/detail?symbol={symbol}"
        try:
            resp = self.session.get(url, timeout=10)
            data = resp.json()
            if data.get("success") and data.get("data"):
                # data could be a list or a single dict
                result = data["data"]
                if isinstance(result, list):
                    for item in result:
                        if item.get("symbol") == symbol:
                            return item
                    return result[0] if result else {}
                return result
        except:
            pass
        return {}

    def get_contract_list(self) -> list:
        """Lấy danh sách tất cả hợp đồng futures đang hoạt động trên MEXC."""
        url = f"{self.PUBLIC_BASE}/api/v1/contract/detail"
        try:
            resp = self.session.get(url, timeout=15)
            data = resp.json()
            if data.get("success") and data.get("data"):
                result = data["data"]
                if isinstance(result, list):
                    return [
                        {"symbol": item["symbol"], "quoteCoin": item.get("quoteCoin", "USDT")}
                        for item in result
                        if item.get("symbol") and item.get("state", 0) == 0
                    ]
        except Exception as e:
            print(f"[ERROR] get_contract_list: {e}")
        return []

    # ─── Private API - Account ───────────────────────────────

    def get_balance(self) -> float:
        resp = self._private_request("GET", "/private/account/assets")
        if resp.get("success") and resp.get("data"):
            assets = resp["data"]
            if isinstance(assets, list):
                for asset in assets:
                    if asset.get("currency") == "USDT":
                        return float(asset.get("availableBalance", 0))
            elif isinstance(assets, dict):
                return float(assets.get("availableBalance", 0))
        return 0.0

    def get_positions(self) -> list:
        resp = self._private_request("GET", "/private/position/open_positions")
        if resp.get("success") and resp.get("data"):
            data = resp["data"]
            return data if isinstance(data, list) else [data]
        return []

    def set_leverage(self, symbol: str, leverage: int, open_type: int = 1) -> dict:
        payload = {
            "symbol": symbol,
            "leverage": leverage,
            "openType": open_type
        }
        return self._private_request("POST", "/private/position/change_leverage", payload)

    # ─── Private API - Orders ────────────────────────────────

    def place_order(self, symbol: str, side: int, vol: str, leverage: int,
                    order_type: int = 5, price: str = "0", open_type: int = 1,
                    reduce_only: bool = False) -> dict:
        payload = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "vol": str(vol),
            "openType": open_type,
            "leverage": leverage,
            "price": str(price),
            "positionMode": 1
        }
        if reduce_only:
            payload["reduceOnly"] = True
        return self._private_request("POST", "/private/order/create", payload)

    def open_long(self, symbol: str, vol: str, leverage: int, open_type: int = 1) -> dict:
        return self.place_order(symbol, 1, vol, leverage, open_type=open_type)

    def open_short(self, symbol: str, vol: str, leverage: int, open_type: int = 1) -> dict:
        return self.place_order(symbol, 3, vol, leverage, open_type=open_type)

    def close_long(self, symbol: str, vol: str, leverage: int = 10, open_type: int = 1) -> dict:
        return self.place_order(symbol, 3, vol, leverage, open_type=open_type, reduce_only=True)

    def close_short(self, symbol: str, vol: str, leverage: int = 10, open_type: int = 1) -> dict:
        return self.place_order(symbol, 1, vol, leverage, open_type=open_type, reduce_only=True)

    # ─── Private API - Trigger Orders (TP/SL) ───────────────

    def place_trigger_order(self, symbol: str, side: int, vol: str, trigger_price: str,
                            trigger_type: int, leverage: int, open_type: int = 1) -> dict:
        # trigger_type: 1 = price >= trigger (dùng cho TP-LONG / SL-SHORT)
        #               2 = price <= trigger (dùng cho SL-LONG / TP-SHORT)
        # trend phải khớp với trigger_type — KHÔNG hardcode = 1
        # reduceOnly=True: CHỈ đóng vị thế, KHÔNG mở vị thế mới
        # (nếu không có reduceOnly thì trigger còn sót sẽ mở vị thế ngược chiều!)
        payload = {
            "symbol": symbol,
            "side": side,
            "vol": str(vol),
            "triggerPrice": str(trigger_price),
            "triggerType": trigger_type,
            "orderType": 5,
            "openType": open_type,
            "leverage": leverage,
            "executeCycle": 1,
            "trend": trigger_type,  # 1=giá tăng>=, 2=giá giảm<=
            "reduceOnly": True  # CRITICAL: chỉ đóng, không mở vị thế mới
        }
        return self._private_request("POST", "/private/planorder/place", payload)

    def place_tp_sl(self, symbol: str, vol: str, tp_price: float, sl_price: float,
                    leverage: int, side: str = "LONG", open_type: int = 1) -> dict:
        results = {"tp": None, "sl": None}

        if side == "LONG":
            if tp_price:
                results["tp"] = self.place_trigger_order(
                    symbol, 3, vol, str(tp_price), 1, leverage, open_type)
            if sl_price:
                results["sl"] = self.place_trigger_order(
                    symbol, 3, vol, str(sl_price), 2, leverage, open_type)
        else:  # SHORT
            if tp_price:
                results["tp"] = self.place_trigger_order(
                    symbol, 1, vol, str(tp_price), 2, leverage, open_type)
            if sl_price:
                results["sl"] = self.place_trigger_order(
                    symbol, 1, vol, str(sl_price), 1, leverage, open_type)

        return results

    def place_dual_tp_sl(self, symbol: str, half_vol: str, full_vol: str,
                         tp1_price: float, tp2_price: float, sl_price: float,
                         leverage: int, side: str = "LONG", open_type: int = 1) -> dict:
        """
        Đặt 3 trigger orders:
          - TP1: half_vol tại tp1_price (50% khoảng TP)
          - TP2: half_vol tại tp2_price (full TP)
          - SL:  full_vol tại sl_price
        """
        results = {"tp1": None, "tp2": None, "sl": None}

        if side == "LONG":
            results["tp1"] = self.place_trigger_order(
                symbol, 3, half_vol, str(tp1_price), 1, leverage, open_type)
            results["tp2"] = self.place_trigger_order(
                symbol, 3, half_vol, str(tp2_price), 1, leverage, open_type)
            results["sl"] = self.place_trigger_order(
                symbol, 3, full_vol, str(sl_price), 2, leverage, open_type)
        else:  # SHORT
            results["tp1"] = self.place_trigger_order(
                symbol, 1, half_vol, str(tp1_price), 2, leverage, open_type)
            results["tp2"] = self.place_trigger_order(
                symbol, 1, half_vol, str(tp2_price), 2, leverage, open_type)
            results["sl"] = self.place_trigger_order(
                symbol, 1, full_vol, str(sl_price), 1, leverage, open_type)

        return results

    def get_trigger_orders(self, symbol: str) -> list:
        resp = self._private_request("GET", "/private/planorder/list/orders",
                                     params={"symbol": symbol})
        if resp.get("success") and resp.get("data"):
            data = resp["data"]
            return data if isinstance(data, list) else [data]
        return []

    def cancel_trigger_order(self, order_id: str, symbol: str) -> dict:
        payload = {"orderId": order_id, "symbol": symbol}
        return self._private_request("POST", "/private/planorder/cancel", payload)

    def cancel_all_trigger_orders(self, symbol: str) -> dict:
        payload = {"symbol": symbol}
        return self._private_request("POST", "/private/planorder/cancel_all", payload)

    # ─── Utilities ───────────────────────────────────────────

    def test_connection(self) -> bool:
        try:
            ticker = self.get_ticker("BTC_USDT")
            return bool(ticker)
        except:
            return False

    def test_auth(self) -> bool:
        try:
            resp = self._private_request("GET", "/private/account/assets")
            return resp.get("success", False)
        except:
            return False
