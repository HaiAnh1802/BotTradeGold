"""
Gold Trading Bot V2 — Web UI (Flask + SocketIO)
Chạy trên localhost:5000
"""

import json
import os
import threading
import time
from datetime import datetime

import pandas as pd
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO

from bot_engine import BotEngine
from mexc_api import MexcAPI

app = Flask(__name__)
app.config['SECRET_KEY'] = 'goldbot-v2-secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

bot = BotEngine()
bot.load_config()

# Background thread to push updates
_update_thread = None
_update_running = False


def _push_updates():
    """Background thread: drain bot logs + push state to clients."""
    global _update_running
    while _update_running:
        # Drain log queue
        logs = []
        while not bot.log_queue.empty():
            try:
                logs.append(bot.log_queue.get_nowait())
            except:
                break

        if logs:
            socketio.emit('logs', {'messages': logs})

        # Push state
        if bot.running:
            # Positions
            symbol = bot.config.get("symbol", "XAUT_USDT")
            pos_list = []
            for p in bot.positions:
                if p.get("symbol") == symbol:
                    side = "LONG" if p.get("positionType") == 1 else "SHORT"
                    pos_list.append({
                        'side': side,
                        'vol': p.get("holdVol", p.get("vol", "?")),
                        'entry': p.get("openAvgPrice", p.get("avgPrice", "?")),
                        'pnl': p.get("unrealisedPnl", p.get("unRealizedPnl", 0)),
                        'leverage': p.get("leverage", "?"),
                    })

            state = {
                'running': bot.running,
                'price': bot.current_price,
                'balance': bot.balance,
                'trend': bot.current_trend,
                'signal': bot.current_signal,
                'indicators': {},
                'positions': pos_list,
            }

            # Clean indicator values (NaN → None)
            for k, v in bot.indicator_values.items():
                if isinstance(v, float) and pd.notna(v):
                    state['indicators'][k] = round(v, 4)
                elif isinstance(v, str):
                    state['indicators'][k] = v
                else:
                    state['indicators'][k] = None

            socketio.emit('state', state)

        socketio.sleep(1.5)


def _start_update_thread():
    global _update_thread, _update_running
    if _update_thread and _update_running:
        return
    _update_running = True
    _update_thread = threading.Thread(target=_push_updates, daemon=True)
    _update_thread.start()


# ═══════════════════════════════════════════════════════════════
#  Routes
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/config', methods=['GET'])
def get_config():
    return jsonify(bot.config)


@app.route('/api/config', methods=['POST'])
def save_config():
    try:
        cfg = request.get_json()
        # Merge with existing config to preserve fields not in UI
        merged = {**bot.config, **cfg}
        bot.save_config(merged)
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 400


@app.route('/api/start', methods=['POST'])
def start_bot():
    bot.load_config()
    ok, msg = bot.start()
    if ok:
        _start_update_thread()
    return jsonify({'ok': ok, 'message': msg})


@app.route('/api/stop', methods=['POST'])
def stop_bot():
    bot.stop()
    return jsonify({'ok': True})


@app.route('/api/status', methods=['GET'])
def status():
    return jsonify({'running': bot.running})


@app.route('/api/test', methods=['POST'])
def test_connection():
    try:
        cfg = bot.config
        api = MexcAPI(u_id=cfg.get("u_id", ""), proxy=cfg.get("proxy", ""))
        conn = api.test_connection()
        auth = False
        balance = 0
        if conn and cfg.get("u_id"):
            auth = api.test_auth()
            if auth:
                balance = api.get_balance()
        return jsonify({'connection': conn, 'auth': auth, 'balance': balance})
    except Exception as e:
        return jsonify({'connection': False, 'error': str(e)})


# Contract list cache — lưu file để không fetch lại mỗi lần restart
_CONTRACT_CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_data", "contract_list.json")
_CONTRACT_CACHE_TTL = 86400  # 24 giờ mới fetch lại
_contract_symbols: list = []


def _load_contract_cache() -> list:
    """Đọc danh sách coin từ file cache."""
    try:
        if os.path.exists(_CONTRACT_CACHE_FILE):
            with open(_CONTRACT_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            age = time.time() - data.get("ts", 0)
            if age < _CONTRACT_CACHE_TTL and data.get("symbols"):
                return data["symbols"]
    except Exception:
        pass
    return []


def _save_contract_cache(symbols: list):
    """Ghi danh sách coin ra file cache."""
    try:
        os.makedirs(os.path.dirname(_CONTRACT_CACHE_FILE), exist_ok=True)
        with open(_CONTRACT_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "symbols": symbols}, f, ensure_ascii=False)
    except Exception as e:
        print(f"[WARN] Không lưu được contract cache: {e}")


# Đọc cache từ file ngay khi khởi động
_contract_symbols = _load_contract_cache()


@app.route('/api/contracts', methods=['GET'])
def get_contracts():
    global _contract_symbols
    # Có sẵn trong bộ nhớ → trả về ngay
    if _contract_symbols:
        return jsonify(_contract_symbols)
    # Thử đọc lại file (phòng trường hợp file được copy vào sau)
    cached = _load_contract_cache()
    if cached:
        _contract_symbols = cached
        return jsonify(_contract_symbols)
    # Fetch từ API rồi lưu file
    try:
        cfg = bot.config
        api = MexcAPI(u_id=cfg.get("u_id", ""), proxy=cfg.get("proxy", ""))
        contracts = api.get_contract_list()
        symbols = sorted([c['symbol'] for c in contracts])
        if symbols:
            _contract_symbols = symbols
            _save_contract_cache(symbols)
        return jsonify(symbols)
    except Exception as e:
        return jsonify([]), 500


@app.route('/api/contracts/refresh', methods=['POST'])
def refresh_contracts():
    """Ép fetch lại từ API và cập nhật file cache."""
    global _contract_symbols
    try:
        cfg = bot.config
        api = MexcAPI(u_id=cfg.get("u_id", ""), proxy=cfg.get("proxy", ""))  # noqa
        contracts = api.get_contract_list()
        symbols = sorted([c['symbol'] for c in contracts])
        if symbols:
            _contract_symbols = symbols
            _save_contract_cache(symbols)
            return jsonify({'ok': True, 'count': len(symbols)})
        return jsonify({'ok': False, 'error': 'Danh sách rỗng'}), 500
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500


# ═══════════════════════════════════════════════════════════════
#  SocketIO events
# ═══════════════════════════════════════════════════════════════

@socketio.on('connect')
def on_connect():
    _start_update_thread()
    socketio.emit('state', {'running': bot.running, 'price': bot.current_price,
                            'balance': bot.balance, 'trend': bot.current_trend,
                            'signal': bot.current_signal})


# ═══════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 50)
    print("  ⚡ Gold Trading Bot V2 — Web UI")
    print("  http://localhost:5000")
    print("=" * 50)
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, allow_unsafe_werkzeug=True)
