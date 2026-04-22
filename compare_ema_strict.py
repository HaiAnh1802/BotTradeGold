"""So sánh backtest trước/sau require_ema_1m_strict."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import load_cache, filter_weekdays, run_backtest, analyze_trades

cfg = json.load(open('config.json', encoding='utf-8'))
symbol   = cfg.get('symbol', 'XAUT_USDT')
trend_tf = cfg.get('trend_timeframe', '15m')
entry_tf = cfg.get('entry_timeframe', '1m')

df_trend = filter_weekdays(load_cache(symbol, trend_tf))
df_entry = filter_weekdays(load_cache(symbol, entry_tf))

base_params = dict(
    tp_factor=cfg.get('tp_factor', 1.0),
    sl_factor=cfg.get('sl_factor', 0.5),
    min_rr=cfg.get('min_rr_ratio', 1.5),
    min_ema_spread=cfg.get('min_ema_spread', 0.15),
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
    min_confluence=cfg.get('min_confluence', 4),
    use_stoch_filter=cfg.get('use_stoch_filter', True),
    use_session_filter=cfg.get('use_session_filter', True),
    skip_hours=cfg.get('skip_hours', []),
    use_trend_exit=cfg.get('use_trend_exit', True),
    cooldown_bars=cfg.get('cooldown', 60),
)

print("Chay BEFORE (require_ema_1m_strict=False)...")
t1, _, _ = run_backtest(df_entry, df_trend, require_ema_1m_strict=False, **base_params)
s1 = analyze_trades(t1)

print("Chay AFTER (require_ema_1m_strict=True)...")
t2, _, _ = run_backtest(df_entry, df_trend, require_ema_1m_strict=True, **base_params)
s2 = analyze_trades(t2)

SEP  = '=' * 57
DASH = '-' * 57

metrics = [
    ('total',           'Total lenh'),
    ('completed',       'Hoan thanh (TP/SL)'),
    ('wins',            'Win'),
    ('losses',          'Lose (SL)'),
    ('winrate',         'Win Rate %'),
    ('total_pnl',       'Total PnL %'),
    ('avg_win',         'Avg Win %'),
    ('avg_loss',        'Avg Loss %'),
    ('long_count',      'LONG lenh'),
    ('long_winrate',    'LONG WR %'),
    ('short_count',     'SHORT lenh'),
    ('short_winrate',   'SHORT WR %'),
    ('max_drawdown',    'Max Drawdown %'),
    ('max_consec_loss', 'Max Consec Loss'),
]

print()
print(SEP)
print('  SO SANH: EMA 1m Strict Alignment (Hard Blocker)')
print('  LONG: EMA5>EMA10>EMA20 | SHORT: EMA5<EMA10<EMA20')
print(SEP)
print(f"  {'Metric':<24} {'BEFORE':>8} {'AFTER':>8} {'Delta':>8}  Note")
print(DASH)

for k, label in metrics:
    v1 = s1.get(k, 0)
    v2 = s2.get(k, 0)
    d  = v2 - v1
    sign = '+' if d > 0 else ''
    # Màu note
    if k in ('winrate', 'total_pnl', 'avg_win', 'long_winrate', 'short_winrate'):
        note = 'TAN' if d > 0.5 else ('GIAM' if d < -0.5 else '  -')
    elif k in ('losses', 'max_drawdown', 'max_consec_loss', 'avg_loss'):
        note = 'TAN' if d < -0.2 else ('GIAM' if d > 0.2 else '  -')
    else:
        note = ''
    print(f"  {label:<24} {v1:>8.2f} {v2:>8.2f} {sign}{d:>7.2f}  {note}")

print(SEP)

# Chi tiết theo loại trigger
if t1 and t2:
    import pandas as pd
    df1 = pd.DataFrame(t1)
    df2 = pd.DataFrame(t2)
    
    print()
    print('  CHI TIET THEO SIDE:')
    for side in ['LONG', 'SHORT']:
        sub1 = df1[df1['side'] == side]
        sub2 = df2[df2['side'] == side]
        tp1 = (sub1['result'] == 'TP').sum() + (sub1['result'] == 'HALF_TP').sum()
        sl1 = (sub1['result'] == 'SL').sum()
        tp2 = (sub2['result'] == 'TP').sum() + (sub2['result'] == 'HALF_TP').sum()
        sl2 = (sub2['result'] == 'SL').sum()
        wr1 = tp1/(tp1+sl1)*100 if (tp1+sl1) > 0 else 0
        wr2 = tp2/(tp2+sl2)*100 if (tp2+sl2) > 0 else 0
        print(f"  {side:>5}  BEFORE: {len(sub1):3d} lenh WR={wr1:.1f}% | "
              f"AFTER: {len(sub2):3d} lenh WR={wr2:.1f}% | Delta WR={wr2-wr1:+.1f}%")

print(SEP)
