"""
Gold Trading Bot V2 — CustomTkinter GUI
"""

import json
import os
import sys
import threading
from datetime import datetime

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from bot_engine import BotEngine

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "8h", "1d"]
MARGIN_TYPES = ["isolated", "cross"]


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("⚡ Gold Trading Bot V2 — XAUT/USDT")
        self.geometry("1280x780")
        self.minsize(1050, 650)

        self.bot = BotEngine()
        self.bot.load_config()

        self._build_ui()
        self._load_config_to_ui()
        self._poll()

    # ═══════════════════════════════════════════════════════════
    #  Layout
    # ═══════════════════════════════════════════════════════════

    def _build_ui(self):
        # ── Sidebar ──────────────────────────────────────────
        self.sidebar = ctk.CTkFrame(self, width=230, corner_radius=0)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        ctk.CTkLabel(self.sidebar, text="⚡ GOLD BOT V2",
                     font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(20, 5))
        ctk.CTkLabel(self.sidebar, text="XAUT / USDT",
                     font=ctk.CTkFont(size=13), text_color="gray").pack()

        sep = ctk.CTkFrame(self.sidebar, height=2, fg_color="gray30")
        sep.pack(fill="x", padx=15, pady=15)

        # Status labels
        self.lbl_status = ctk.CTkLabel(self.sidebar, text="● Offline",
                                       font=ctk.CTkFont(size=14), text_color="#ff5555")
        self.lbl_status.pack(pady=3)

        self.lbl_balance = ctk.CTkLabel(self.sidebar, text="Balance: —",
                                        font=ctk.CTkFont(size=13))
        self.lbl_balance.pack(pady=3)

        self.lbl_trend = ctk.CTkLabel(self.sidebar, text="Trend: —",
                                      font=ctk.CTkFont(size=13))
        self.lbl_trend.pack(pady=3)

        self.lbl_price = ctk.CTkLabel(self.sidebar, text="Price: —",
                                      font=ctk.CTkFont(size=15, weight="bold"))
        self.lbl_price.pack(pady=8)

        sep2 = ctk.CTkFrame(self.sidebar, height=2, fg_color="gray30")
        sep2.pack(fill="x", padx=15, pady=10)

        # Buttons
        self.btn_start = ctk.CTkButton(self.sidebar, text="▶  Khởi động Bot",
                                       command=self._start_bot, height=42,
                                       font=ctk.CTkFont(size=14, weight="bold"))
        self.btn_start.pack(padx=20, pady=5, fill="x")

        self.btn_stop = ctk.CTkButton(self.sidebar, text="■  Dừng Bot",
                                      command=self._stop_bot, height=42,
                                      fg_color="#cc3333", hover_color="#aa2222",
                                      font=ctk.CTkFont(size=14, weight="bold"),
                                      state="disabled")
        self.btn_stop.pack(padx=20, pady=5, fill="x")

        self.btn_test = ctk.CTkButton(self.sidebar, text="🔗 Test kết nối",
                                      command=self._test_connection, height=36,
                                      fg_color="gray30", hover_color="gray40",
                                      font=ctk.CTkFont(size=12))
        self.btn_test.pack(padx=20, pady=(15, 5), fill="x")

        # ── Main ─────────────────────────────────────────────
        self.main = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.main.pack(side="right", fill="both", expand=True, padx=5, pady=5)

        self.tabs = ctk.CTkTabview(self.main, corner_radius=8)
        self.tabs.pack(fill="both", expand=True)

        self.tab_settings = self.tabs.add("⚙ Cài đặt")
        self.tab_dashboard = self.tabs.add("📊 Dashboard")
        self.tab_chart = self.tabs.add("📈 Biểu đồ")
        self.tab_log = self.tabs.add("📋 Nhật ký")

        self._build_settings_tab()
        self._build_dashboard_tab()
        self._build_chart_tab()
        self._build_log_tab()

    # ─── Settings Tab ────────────────────────────────────────

    def _build_settings_tab(self):
        container = ctk.CTkScrollableFrame(self.tab_settings)
        container.pack(fill="both", expand=True, padx=5, pady=5)

        # --- API ---
        self._section(container, "🔑 API")
        self.ent_uid = self._field(container, "u_id (Cookie)", width=420)
        self.ent_proxy = self._field(container, "Proxy (http://user:pass@host:port)", width=420)

        # --- Trading ---
        self._section(container, "💰 Giao dịch")
        row_t = ctk.CTkFrame(container, fg_color="transparent")
        row_t.pack(fill="x", pady=2)
        self.ent_symbol = self._field(row_t, "Symbol", default="XAUT_USDT", side="left")
        self.ent_leverage = self._field(row_t, "Leverage", default="10", width=80, side="left")
        self.opt_margin = self._dropdown(row_t, "Margin", MARGIN_TYPES, side="left")
        self.ent_size = self._field(row_t, "Size (USDT)", default="5", width=90, side="left")
        self.ent_max_pos = self._field(row_t, "Max vị thế", default="1", width=70, side="left")

        # --- Timeframes ---
        self._section(container, "⏱ Timeframe")
        row_tf = ctk.CTkFrame(container, fg_color="transparent")
        row_tf.pack(fill="x", pady=2)
        self.opt_trend_tf = self._dropdown(row_tf, "Nến xu hướng", TIMEFRAMES, default="15m", side="left")
        self.opt_entry_tf = self._dropdown(row_tf, "Nến vào lệnh", TIMEFRAMES, default="1m", side="left")

        # --- Indicators ---
        self._section(container, "📐 Chỉ báo")
        row_i = ctk.CTkFrame(container, fg_color="transparent")
        row_i.pack(fill="x", pady=2)
        self.ent_ema_fast = self._field(row_i, "EMA nhanh", default="5", width=70, side="left")
        self.ent_ema_mid = self._field(row_i, "EMA trung", default="10", width=70, side="left")
        self.ent_ema_slow = self._field(row_i, "EMA chậm", default="20", width=70, side="left")
        self.ent_bb_period = self._field(row_i, "BB chu kỳ", default="20", width=70, side="left")
        self.ent_bb_std = self._field(row_i, "BB std", default="2.0", width=70, side="left")

        # --- Strategy ---
        self._section(container, "🎯 Chiến lược")
        row_s = ctk.CTkFrame(container, fg_color="transparent")
        row_s.pack(fill="x", pady=2)
        self.ent_tp_factor = self._field(row_s, "TP factor", default="1.0", width=80, side="left")
        self.ent_sl_factor = self._field(row_s, "SL factor", default="0.5", width=80, side="left")
        self.ent_min_rr = self._field(row_s, "Min R:R", default="1.5", width=80, side="left")
        self.ent_ema_spread = self._field(row_s, "EMA Spread 15m", default="0.15", width=80, side="left")
        self.ent_scan = self._field(row_s, "Quét (giây)", default="10", width=80, side="left")
        self.ent_cooldown = self._field(row_s, "Cooldown (giây)", default="60", width=100, side="left")

        # Save button
        ctk.CTkButton(container, text="💾 Lưu cài đặt", command=self._save_config,
                      height=40, font=ctk.CTkFont(size=14, weight="bold")
                      ).pack(pady=20)

    # ─── Dashboard Tab ───────────────────────────────────────

    def _build_dashboard_tab(self):
        top = ctk.CTkFrame(self.tab_dashboard)
        top.pack(fill="x", padx=10, pady=10)

        self.lbl_signal = ctk.CTkLabel(top, text="Tín hiệu: Đang chờ...",
                                       font=ctk.CTkFont(size=14), wraplength=700,
                                       justify="left")
        self.lbl_signal.pack(anchor="w", padx=10, pady=5)

        # Indicator table
        ind_frame = ctk.CTkFrame(self.tab_dashboard)
        ind_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(ind_frame, text="Chỉ báo (Entry TF)",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=10, pady=(5, 0))

        self.ind_labels = {}
        grid = ctk.CTkFrame(ind_frame, fg_color="transparent")
        grid.pack(fill="x", padx=10, pady=5)
        for i, name in enumerate(["EMA5", "EMA10", "EMA20", "BB Upper", "BB Middle", "BB Lower", "BB Width"]):
            col = i % 4
            row = i // 4
            f = ctk.CTkFrame(grid, fg_color="transparent")
            f.grid(row=row, column=col, padx=10, pady=3, sticky="w")
            ctk.CTkLabel(f, text=f"{name}:", font=ctk.CTkFont(size=12),
                         text_color="gray").pack(side="left")
            lbl = ctk.CTkLabel(f, text="—", font=ctk.CTkFont(size=12, weight="bold"))
            lbl.pack(side="left", padx=5)
            self.ind_labels[name] = lbl

        # Positions
        pos_frame = ctk.CTkFrame(self.tab_dashboard)
        pos_frame.pack(fill="both", expand=True, padx=10, pady=5)

        ctk.CTkLabel(pos_frame, text="Vị thế đang mở",
                     font=ctk.CTkFont(size=13, weight="bold")).pack(anchor="w", padx=10, pady=(5, 0))

        self.pos_text = ctk.CTkTextbox(pos_frame, height=180, font=ctk.CTkFont(size=12))
        self.pos_text.pack(fill="both", expand=True, padx=10, pady=5)

    # ─── Chart Tab ───────────────────────────────────────────

    def _build_chart_tab(self):
        self.fig = Figure(figsize=(10, 5), dpi=100, facecolor='#1a1a2e')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor('#1a1a2e')

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab_chart)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        btn_frame = ctk.CTkFrame(self.tab_chart, fg_color="transparent")
        btn_frame.pack(fill="x", padx=10, pady=5)
        ctk.CTkButton(btn_frame, text="🔄 Cập nhật biểu đồ", command=self._refresh_chart,
                      width=160).pack(side="left", padx=5)
        self.chart_tf_var = ctk.StringVar(value="entry")
        ctk.CTkSegmentedButton(btn_frame, values=["entry", "trend"],
                               variable=self.chart_tf_var, width=200).pack(side="left", padx=10)

    # ─── Log Tab ─────────────────────────────────────────────

    def _build_log_tab(self):
        self.log_text = ctk.CTkTextbox(self.tab_log, font=ctk.CTkFont(family="Consolas", size=12))
        self.log_text.pack(fill="both", expand=True, padx=5, pady=5)

        btn_clear = ctk.CTkButton(self.tab_log, text="Xóa nhật ký", width=120,
                                  command=lambda: self.log_text.delete("1.0", "end"),
                                  fg_color="gray30", hover_color="gray40")
        btn_clear.pack(pady=5)

    # ═══════════════════════════════════════════════════════════
    #  Helpers for building settings fields
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def _section(parent, text):
        ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(size=15, weight="bold")
                     ).pack(anchor="w", padx=5, pady=(15, 3))

    @staticmethod
    def _field(parent, label, default="", width=180, side=None):
        f = ctk.CTkFrame(parent, fg_color="transparent")
        if side:
            f.pack(side=side, padx=5, pady=2)
        else:
            f.pack(anchor="w", padx=5, pady=2)
        ctk.CTkLabel(f, text=label, font=ctk.CTkFont(size=12), text_color="gray").pack(anchor="w")
        ent = ctk.CTkEntry(f, width=width)
        ent.insert(0, default)
        ent.pack(anchor="w")
        return ent

    @staticmethod
    def _dropdown(parent, label, values, default=None, side=None):
        f = ctk.CTkFrame(parent, fg_color="transparent")
        if side:
            f.pack(side=side, padx=5, pady=2)
        else:
            f.pack(anchor="w", padx=5, pady=2)
        ctk.CTkLabel(f, text=label, font=ctk.CTkFont(size=12), text_color="gray").pack(anchor="w")
        opt = ctk.CTkOptionMenu(f, values=values, width=130)
        if default:
            opt.set(default)
        opt.pack(anchor="w")
        return opt

    # ═══════════════════════════════════════════════════════════
    #  Config load / save
    # ═══════════════════════════════════════════════════════════

    def _load_config_to_ui(self):
        c = self.bot.config
        self._set(self.ent_uid, c.get("u_id", ""))
        self._set(self.ent_proxy, c.get("proxy", ""))
        self._set(self.ent_symbol, c.get("symbol", "XAUT_USDT"))
        self._set(self.ent_leverage, str(c.get("leverage", 10)))
        self.opt_margin.set(c.get("margin_type", "isolated"))
        self._set(self.ent_size, str(c.get("position_size_usdt", 5)))
        self._set(self.ent_max_pos, str(c.get("max_positions", 1)))
        self.opt_trend_tf.set(c.get("trend_timeframe", "15m"))
        self.opt_entry_tf.set(c.get("entry_timeframe", "1m"))
        self._set(self.ent_ema_fast, str(c.get("ema_fast", 5)))
        self._set(self.ent_ema_mid, str(c.get("ema_mid", 10)))
        self._set(self.ent_ema_slow, str(c.get("ema_slow", 20)))
        self._set(self.ent_bb_period, str(c.get("bb_period", 20)))
        self._set(self.ent_bb_std, str(c.get("bb_std", 2.0)))
        self._set(self.ent_tp_factor, str(c.get("tp_factor", 1.0)))
        self._set(self.ent_sl_factor, str(c.get("sl_factor", 0.5)))
        self._set(self.ent_min_rr, str(c.get("min_rr_ratio", 1.5)))
        self._set(self.ent_ema_spread, str(c.get("min_ema_spread", 0.15)))
        self._set(self.ent_scan, str(c.get("scan_interval", 10)))
        self._set(self.ent_cooldown, str(c.get("cooldown", 60)))

    @staticmethod
    def _set(entry, val):
        entry.delete(0, "end")
        entry.insert(0, val)

    def _gather_config(self) -> dict:
        return {
            "u_id": self.ent_uid.get().strip(),
            "proxy": self.ent_proxy.get().strip(),
            "symbol": self.ent_symbol.get().strip() or "XAUT_USDT",
            "trend_timeframe": self.opt_trend_tf.get(),
            "entry_timeframe": self.opt_entry_tf.get(),
            "leverage": int(self.ent_leverage.get() or 10),
            "margin_type": self.opt_margin.get(),
            "position_size_usdt": float(self.ent_size.get() or 5),
            "max_positions": int(self.ent_max_pos.get() or 1),
            "tp_factor": float(self.ent_tp_factor.get() or 1.0),
            "sl_factor": float(self.ent_sl_factor.get() or 0.5),
            "min_rr_ratio": float(self.ent_min_rr.get() or 1.5),
            "min_ema_spread": float(self.ent_ema_spread.get() or 0.15),
            "ema_fast": int(self.ent_ema_fast.get() or 5),
            "ema_mid": int(self.ent_ema_mid.get() or 10),
            "ema_slow": int(self.ent_ema_slow.get() or 20),
            "bb_period": int(self.ent_bb_period.get() or 20),
            "bb_std": float(self.ent_bb_std.get() or 2.0),
            "scan_interval": int(self.ent_scan.get() or 10),
            "cooldown": int(self.ent_cooldown.get() or 60),
        }

    def _save_config(self):
        try:
            cfg = self._gather_config()
            self.bot.save_config(cfg)
            self._add_log("[INFO] Đã lưu cài đặt!")
        except Exception as e:
            self._add_log(f"[ERROR] Lỗi lưu cài đặt: {e}")

    # ═══════════════════════════════════════════════════════════
    #  Bot control
    # ═══════════════════════════════════════════════════════════

    def _start_bot(self):
        try:
            cfg = self._gather_config()
            self.bot.save_config(cfg)
        except Exception as e:
            self._add_log(f"[ERROR] Config không hợp lệ: {e}")
            return

        ok, msg = self.bot.start()
        if ok:
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal")
            self.lbl_status.configure(text="● Online", text_color="#55ff55")
        else:
            self._add_log(f"[ERROR] {msg}")

    def _stop_bot(self):
        self.bot.stop()
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.lbl_status.configure(text="● Offline", text_color="#ff5555")

    def _test_connection(self):
        def _run():
            uid = self.ent_uid.get().strip()
            proxy = self.ent_proxy.get().strip()
            from mexc_api import MexcAPI
            api = MexcAPI(u_id=uid, proxy=proxy)

            conn = api.test_connection()
            self._add_log(f"Kết nối MEXC: {'OK' if conn else 'THẤT BẠI'}")

            if uid:
                auth = api.test_auth()
                self._add_log(f"Xác thực API: {'OK' if auth else 'THẤT BẠI'}")
                if auth:
                    bal = api.get_balance()
                    self._add_log(f"Balance: ${bal:,.2f}")
            else:
                self._add_log("Bỏ qua xác thực (chưa nhập u_id)")

        threading.Thread(target=_run, daemon=True).start()

    # ═══════════════════════════════════════════════════════════
    #  Periodic UI update
    # ═══════════════════════════════════════════════════════════

    def _poll(self):
        # Drain log queue
        while not self.bot.log_queue.empty():
            try:
                msg = self.bot.log_queue.get_nowait()
                self._add_log(msg)
            except:
                break

        # Update sidebar
        if self.bot.running:
            price = self.bot.current_price
            self.lbl_price.configure(text=f"${price:,.2f}" if price else "Price: —")
            self.lbl_balance.configure(text=f"Balance: ${self.bot.balance:,.2f}")

            trend = self.bot.current_trend
            color = {"BULLISH": "#55ff55", "BEARISH": "#ff5555"}.get(trend, "gray")
            self.lbl_trend.configure(text=f"Trend: {trend}", text_color=color)

            # Dashboard
            self.lbl_signal.configure(text=f"Tín hiệu: {self.bot.current_signal}")

            for name, lbl in self.ind_labels.items():
                val = self.bot.indicator_values.get(name)
                if val is not None and not (isinstance(val, float) and val != val):
                    lbl.configure(text=f"{val:,.2f}")
                else:
                    lbl.configure(text="—")

            # Positions
            self._update_positions()

        self.after(1500, self._poll)

    def _update_positions(self):
        self.pos_text.configure(state="normal")
        self.pos_text.delete("1.0", "end")

        symbol = self.bot.config.get("symbol", "XAUT_USDT")
        for pos in self.bot.positions:
            if pos.get("symbol") != symbol:
                continue
            side = "LONG" if pos.get("positionType") == 1 else "SHORT"
            vol = pos.get("holdVol", pos.get("vol", "?"))
            entry = pos.get("openAvgPrice", pos.get("avgPrice", "?"))
            pnl = pos.get("unrealisedPnl", pos.get("unRealizedPnl", 0))
            lev = pos.get("leverage", "?")
            self.pos_text.insert("end",
                                 f"  {side}  |  Vol: {vol}  |  Entry: {entry}  |  "
                                 f"PnL: {pnl}  |  Lever: {lev}x\n")

        if not self.bot.positions:
            self.pos_text.insert("end", "  Không có vị thế nào.\n")

        self.pos_text.configure(state="disabled")

    # ═══════════════════════════════════════════════════════════
    #  Chart
    # ═══════════════════════════════════════════════════════════

    def _refresh_chart(self):
        choice = self.chart_tf_var.get()
        df = self.bot.entry_data if choice == "entry" else self.bot.trend_data

        if df is None or df.empty:
            self._add_log("[WARN] Chưa có dữ liệu biểu đồ. Hãy khởi động bot trước.")
            return

        self.ax.clear()
        self.ax.set_facecolor('#1a1a2e')

        n = min(len(df), 60)
        d = df.tail(n).reset_index(drop=True)
        x = range(len(d))

        # Price
        self.ax.plot(x, d['close'], color='white', linewidth=1.2, label='Close')

        # EMAs
        if 'ema_fast' in d.columns:
            self.ax.plot(x, d['ema_fast'], color='#FFD700', linewidth=0.9, label='EMA5')
        if 'ema_mid' in d.columns:
            self.ax.plot(x, d['ema_mid'], color='#00BFFF', linewidth=0.9, label='EMA10')
        if 'ema_slow' in d.columns:
            self.ax.plot(x, d['ema_slow'], color='#FF8C00', linewidth=0.9, label='EMA20')

        # Bollinger Bands
        if 'bb_upper' in d.columns and 'bb_lower' in d.columns:
            self.ax.plot(x, d['bb_upper'], color='#888888', linewidth=0.7, linestyle='--')
            self.ax.plot(x, d['bb_lower'], color='#888888', linewidth=0.7, linestyle='--')
            self.ax.plot(x, d['bb_middle'], color='#888888', linewidth=0.5, linestyle=':')
            self.ax.fill_between(x, d['bb_lower'], d['bb_upper'], alpha=0.08, color='white')

        tf_label = self.bot.config.get(
            "entry_timeframe" if choice == "entry" else "trend_timeframe", "?"
        )
        self.ax.set_title(f"XAUT/USDT — {tf_label}", color='white', fontsize=12)
        self.ax.legend(loc='upper left', fontsize=8, facecolor='#1a1a2e',
                       edgecolor='gray', labelcolor='white')
        self.ax.tick_params(colors='gray')
        for spine in self.ax.spines.values():
            spine.set_color('gray30')
        self.ax.grid(True, alpha=0.15)

        self.fig.tight_layout()
        self.canvas.draw()

    # ═══════════════════════════════════════════════════════════
    #  Log helper
    # ═══════════════════════════════════════════════════════════

    def _add_log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        if not msg.startswith("["):
            msg = f"[{ts}] {msg}"
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")


# ═══════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = App()
    app.mainloop()
