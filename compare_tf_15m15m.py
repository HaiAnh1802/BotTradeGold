"""So sánh backtest: trend=15m + entry=1m (hiện tại) vs trend=15m + entry=15m (mới)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import load_cache, filter_weekdays, run_backtest, analyze_trades, print_report

cfg = json.load(open('config.json', encoding='utf-8'))
symbol = cfg.get('symbol', 'XAUT_USDT')

df_15m = filter_weekdays(load_cache(symbol, '15m'))
df_1m  = filter_weekdays(load_cache(symbol, '1m'))

base_params = dict(
    tp_factor=cfg.get('tp_factor', 1.0),
    sl_factor=cfg.get('sl_factor', 0.5),
    min_rr=cfg.get('min_rr_ratio', 1.5),
    min_ema_spread=cfg.get('min_ema_spread', 0.15),
    min_ema_spread_entry=cfg.get('min_ema_spread_entry', 0.08),
    min_adx=cfg.get('min_adx', 20),
    use_macd_filter=cfg.get('use_macd_filter', False),
    use_willr_filter=cfg.get('use_willr_filter', True),
    willr_low=cfg.get('willr_low', -85),
    willr_high=cfg.get('willr_high', -15),
    use_atr_filter=cfg.get('use_atr_filter', True),
    use_rsi5_filter=cfg.get('use_rsi5_filter', True),
    rsi5_long_min=cfg.get('rsi5_long_min', 57),
    rsi5_short_max=cfg.get('rsi5_short_max', 45),
    min_atr_pct=cfg.get('min_atr_pct', 0.1),
    require_entry_ema_align=cfg.get('require_entry_ema_align', False),
    require_ema_1m_strict=cfg.get('require_ema_1m_strict', False),
    min_confluence=cfg.get('min_confluence', 4),
    use_stoch_filter=cfg.get('use_stoch_filter', True),
    use_session_filter=cfg.get('use_session_filter', True),
    skip_hours=cfg.get('skip_hours', []),
    use_trend_exit=cfg.get('use_trend_exit', True),
    cooldown_bars=cfg.get('cooldown', 60),
)

SEP  = '=' * 60
DASH = '-' * 60

# ── A: Hiện tại — trend=15m, entry=1m ───────────────────────
print('\nChay A: trend=15m, entry=1m (hien tai)...')
tA, _, _ = run_backtest(df_1m, df_15m, **base_params)
sA = analyze_trades(tA)

# ── B: Mới — trend=15m, entry=15m ────────────────────────────
print('Chay B: trend=15m, entry=15m (moi)...')
tB, _, _ = run_backtest(df_15m, df_15m, **base_params)
sB = analyze_trades(tB)

# ── Bảng so sánh ─────────────────────────────────────────────
metrics = [
    ('total',           'Total lenh'),
    ('completed',       'Hoan thanh (TP/SL)'),
    ('wins',            'Thang'),
    ('full_tp',         'Full TP'),
    ('half_tp',         'Half TP (BE)'),
    ('losses',          'Thua (SL)'),
    ('winrate',         'Win Rate %'),
    ('total_pnl',       'Total PnL %'),
    ('avg_pnl',         'Avg PnL/lenh %'),
    ('avg_win',         'Avg Win %'),
    ('avg_loss',        'Avg Loss %'),
    ('long_count',      'LONG lenh'),
    ('long_winrate',    'LONG WR %'),
    ('short_count',     'SHORT lenh'),
    ('short_winrate',   'SHORT WR %'),
    ('max_drawdown',    'Max Drawdown %'),
    ('max_consec_loss', 'Max Consec Loss'),
    ('avg_duration_min','Avg Duration (min)'),
]

print()
print(SEP)
print('  SO SANH TIMEFRAME')
print('  A: trend=15m + entry=1m  (hien tai)')
print('  B: trend=15m + entry=15m (moi)')
print(SEP)
print(f"  {'Metric':<24} {'A (1m)':>9} {'B (15m)':>9} {'Delta':>8}")
print(DASH)

for k, label in metrics:
    vA = sA.get(k, 0) or 0
    vB = sB.get(k, 0) or 0
    d  = vB - vA
    sign = '+' if d > 0 else ''
    better = ''
    if k in ('winrate', 'total_pnl', 'avg_win', 'long_winrate', 'short_winrate', 'avg_pnl'):
        better = ' <TAN' if d > 0.5 else (' <GIAM' if d < -0.5 else '')
    elif k in ('losses', 'max_drawdown', 'max_consec_loss'):
        better = ' <TAN' if d < -0.2 else (' <GIAM' if d > 0.2 else '')
    print(f"  {label:<24} {vA:>9.2f} {vB:>9.2f} {sign}{d:>7.2f}{better}")

print(SEP)

# ── Chi tiết B ───────────────────────────────────────────────
print()
print_report(tB, sB)
