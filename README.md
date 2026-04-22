# ⚡ Gold Trading Bot V2 — XAUT/USDT

Bot giao dịch tự động **Vàng (XAUT/USDT)** trên sàn **MEXC Futures**, sử dụng chiến lược đa khung thời gian kết hợp EMA, Bollinger Bands, ADX và phát hiện chế độ thị trường bằng HMM.

---

## Tính năng chính

- **Chiến lược Dual-Timeframe**: Xác định xu hướng trên 15m, tìm điểm vào lệnh trên 1m
- **Bộ lọc đa tầng**: RSI5, ADX, ATR, Stochastic, Williams %R, MACD (tùy bật/tắt)
- **HMM Regime Detection**: Phân loại thị trường thành TRENDING / RANGING / VOLATILE để tránh giao dịch sai pha
- **Session Filter**: Tự động bỏ qua các khung giờ xấu và cuối tuần
- **OB/OS Blocker**: Chặn lệnh khi thị trường quá mua / quá bán trên 15m (RSI14 + Stoch combo)
- **Partial TP**: Chốt một nửa vị thế tại TP1, phần còn lại trailing đến TP2
- **Giao diện Desktop** (CustomTkinter) và **Giao diện Web** (Flask + SocketIO)
- **Backtest** với cache CSV, không cần gọi API lại
- **Trade log** tự động ghi vào `trade_log.csv`

---

## Cấu trúc dự án

```
BottradeGoldV2/
├── app.py               # Giao diện Desktop (CustomTkinter)
├── web_app.py           # Giao diện Web (Flask + SocketIO)
├── bot_engine.py        # Vòng lặp giao dịch chính (background thread)
├── strategy.py          # Logic chiến lược: detect_trend + detect_entry
├── indicators.py        # Tính toán chỉ báo kỹ thuật (EMA, BB, RSI, ATR,...)
├── regime_detector.py   # Phát hiện chế độ thị trường bằng HMM
├── mexc_api.py          # Wrapper MEXC Futures API
├── backtest.py          # Backtest + cache dữ liệu
├── config.json          # Toàn bộ tham số cấu hình
├── trade_log.csv        # Lịch sử giao dịch
├── requirements.txt     # Thư viện cần thiết
├── cache_data/          # Cache dữ liệu nến (CSV)
└── templates/           # Template HTML cho Web UI
```

---

## Yêu cầu

- Python **3.9+**
- Tài khoản MEXC Futures với API Key và Secret
- (Tùy chọn) Proxy nếu truy cập từ Việt Nam bị hạn chế

---

## Cài đặt

```bash
# Clone hoặc giải nén dự án
cd BottradeGoldV2

# Cài thư viện
pip install -r requirements.txt
```

---

## Cấu hình (`config.json`)

| Tham số              | Mặc định    | Mô tả                                            |
| -------------------- | ----------- | ------------------------------------------------ |
| `api_key`            | —           | MEXC API Key                                     |
| `api_secret`         | —           | MEXC API Secret                                  |
| `proxy`              | —           | HTTP proxy (để trống nếu không dùng)             |
| `symbol`             | `XAUT_USDT` | Cặp giao dịch                                    |
| `trend_timeframe`    | `15m`       | Khung thời gian xác định xu hướng                |
| `entry_timeframe`    | `1m`        | Khung thời gian vào lệnh                         |
| `leverage`           | `50`        | Đòn bẩy                                          |
| `margin_type`        | `cross`     | Loại margin (`cross` / `isolated`)               |
| `position_size_usdt` | `5`         | Kích thước lệnh (USDT)                           |
| `max_positions`      | `1`         | Số lệnh tối đa cùng lúc                          |
| `tp_factor`          | `2`         | Hệ số Take Profit (nhân ATR)                     |
| `sl_factor`          | `0.5`       | Hệ số Stop Loss (nhân ATR)                       |
| `min_rr_ratio`       | `1.5`       | Tỉ lệ Risk/Reward tối thiểu                      |
| `scan_interval`      | `10`        | Chu kỳ quét (giây)                               |
| `cooldown`           | `60`        | Thời gian chờ sau lệnh (giây)                    |
| `min_adx`            | `20`        | ADX tối thiểu để xác nhận xu hướng               |
| `use_hmm_regime`     | `true`      | Bật/tắt HMM Regime Detection                     |
| `use_session_filter` | `true`      | Bật/tắt lọc theo giờ                             |
| `skip_hours`         | `[3, 4, 7]` | Các giờ UTC bị bỏ qua                            |
| `skip_weekend`       | `true`      | Bỏ qua cuối tuần                                 |
| `use_ob_os_blocker`  | `true`      | Chặn lệnh khi OB/OS trên 15m                     |
| `use_rsi5_filter`    | `true`      | Bật bộ lọc RSI5                                  |
| `use_stoch_filter`   | `true`      | Bật bộ lọc Stochastic                            |
| `use_atr_filter`     | `true`      | Bật bộ lọc ATR (loại bỏ thị trường ít biến động) |
| `min_confluence`     | `2`         | Số bộ lọc tối thiểu phải đồng thuận              |

---

## Chiến lược giao dịch

### 1. Xác định xu hướng (15m)

- **BULLISH**: EMA5 > EMA10 > EMA20, ADX ≥ `min_adx`, EMA spread đủ rộng
- **BEARISH**: EMA5 < EMA10 < EMA20, ADX ≥ `min_adx`, EMA spread đủ rộng
- **NEUTRAL**: Không thỏa điều kiện → không giao dịch

### 2. Tìm điểm vào lệnh (1m)

- Giá chạm dải Bollinger Lower (LONG) hoặc Upper (SHORT)
- EMA1m xếp theo chiều xu hướng
- Confluence score ≥ `min_confluence` từ các bộ lọc: RSI5, Stoch, ATR, WillR, MACD

### 3. Bảo vệ vị thế

- **TP1**: Chốt 50% khối lượng tại mức TP1 (ATR × `tp_factor / 2`)
- **TP2**: Chốt phần còn lại tại TP2 (ATR × `tp_factor`)
- **SL**: Cắt lỗ toàn bộ tại SL (ATR × `sl_factor`)
- **Trend Exit**: Thoát sớm nếu xu hướng 15m đổi chiều

---

## Chạy bot

### Giao diện Desktop

```bash
python app.py
```

### Giao diện Web (localhost:5000)

```bash
python web_app.py
```

Mở trình duyệt tại `http://localhost:5000`

---

## Backtest

```bash
python backtest.py
```

Dữ liệu nến được cache tại `cache_data/` (CSV). Lần chạy đầu sẽ tải từ API, các lần sau dùng cache.

---

## Lưu ý bảo mật

- **Không** commit `config.json` lên Git vì chứa API Key và Secret.
- Thêm `config.json` vào `.gitignore`:
  ```
  config.json
  cache_data/
  trade_log.csv
  ```
- Chỉ cấp quyền **Trade** cho API Key, không cấp quyền Withdraw.

---

## Disclaimer

Bot này được tạo cho mục đích học tập và nghiên cứu. Giao dịch futures với đòn bẩy cao mang rủi ro mất vốn rất lớn. Tác giả không chịu trách nhiệm về bất kỳ tổn thất tài chính nào.
