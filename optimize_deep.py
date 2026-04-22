"""
Tối ưu WR sâu — dựa trên config hiện tại (WR=61.1%, 108 trades)
Test: session hours, cooldown, ADX, TP/SL fine-tune, BB width, combo
"""
import json, time, os, sys
import numpy as np
import pandas as pd
from datetime import datetime
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indicators import add_indicators
from strategy import detect_trend, detect_entry

with open("config.json", encoding="utf-8") as f:
    CFG = json.load(f)

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_data")

def load_data():
    df_1m = pd.read_csv(os.path.join(CACHE_DIR, "XAUT_USDT_1m.csv"))
    df_15m = pd.read_csv(os.path.join(CACHE_DIR, "XAUT_USDT_15m.csv"))
    for df in [df_1m, df_15m]:
        for c in ['open','high','low','close','volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df['time'] = pd.to_numeric(df['time'], errors='coerce')
        df['_dow'] = pd.to_datetime(df['time'], unit='s').dt.dayofweek
    df_1m = df_1m[df_1m['_dow']<5].drop(columns=['_dow']).reset_index(drop=True)
    df_15m = df_15m[df_15m['_dow']<5].drop(columns=['_dow']).reset_index(drop=True)
    return df_1m, df_15m

def fast_backtest(df_1m_ind, df_15m_ind, trend_cache, times_15m, **kw):
    tp_f = kw.get('tp_factor',1.0); sl_f = kw.get('sl_factor',0.5)
    min_rr = kw.get('min_rr',1.5); cd_bars = kw.get('cooldown_bars',60)
    use_macd = kw.get('use_macd_filter',False)
    use_willr = kw.get('use_willr_filter',True)
    use_atr = kw.get('use_atr_filter',True)
    use_rsi5 = kw.get('use_rsi5_filter',True)
    rsi5_l = kw.get('rsi5_long_min',57); rsi5_s = kw.get('rsi5_short_max',45)
    min_atr = kw.get('min_atr_pct',0.10)
    ema_align = kw.get('require_entry_ema_align',False)
    min_conf = kw.get('min_confluence',4)
    use_sess = kw.get('use_session_filter',True)
    skip_h = kw.get('skip_hours',[3,4,7])
    min_ema_se = kw.get('min_ema_spread_entry',0)
    min_bbw = kw.get('min_bb_width',0)

    trades = []; in_pos = False; cd_until = 0; pos = None; half = False; lb = 35

    def get_trend(ts):
        idx = np.searchsorted(times_15m, ts, side='right') - 1
        return trend_cache[times_15m[idx]] if idx >= 0 else "NEUTRAL"

    for i in range(lb, len(df_1m_ind)):
        bar = df_1m_ind.iloc[i]; ts = bar['time']
        if in_pos and pos:
            h=bar['high']; l=bar['low']; e=pos['entry']
            if pos['side']=='LONG':
                htp=e+(pos['tp']-e)*0.5
                if l<=pos['sl']:
                    pnl=pos.get('pnl_half',0) if half else ((pos['sl']-e)/e)*100
                    trades.append({'pnl':pnl,'result':'HALF_TP' if half else 'SL'})
                    in_pos=False;half=False;cd_until=i+cd_bars;pos=None;continue
                if not half and h>=htp:
                    pos['pnl_half']=((htp-e)/e)*100*0.5;pos['sl']=e;half=True
                if h>=pos['tp']:
                    pnl=pos['pnl_half']+((pos['tp']-e)/e)*100*0.5 if half else ((pos['tp']-e)/e)*100
                    trades.append({'pnl':pnl,'result':'TP'})
                    in_pos=False;half=False;cd_until=i+cd_bars;pos=None;continue
            else:
                htp=e-(e-pos['tp'])*0.5
                if h>=pos['sl']:
                    pnl=pos.get('pnl_half',0) if half else ((e-pos['sl'])/e)*100
                    trades.append({'pnl':pnl,'result':'HALF_TP' if half else 'SL'})
                    in_pos=False;half=False;cd_until=i+cd_bars;pos=None;continue
                if not half and l<=htp:
                    pos['pnl_half']=((e-htp)/e)*100*0.5;pos['sl']=e;half=True
                if l<=pos['tp']:
                    pnl=pos['pnl_half']+((e-pos['tp'])/e)*100*0.5 if half else ((e-pos['tp'])/e)*100
                    trades.append({'pnl':pnl,'result':'TP'})
                    in_pos=False;half=False;cd_until=i+cd_bars;pos=None;continue
        if in_pos or i<cd_until: continue
        trend=get_trend(ts)
        if use_sess and skip_h:
            if datetime.fromtimestamp(ts).hour in skip_h: continue
        w=df_1m_ind.iloc[max(0,i-lb):i+1].copy().reset_index(drop=True)
        sig=detect_entry(w,trend,tp_f,sl_f,min_rr,
            min_ema_spread_entry=min_ema_se,min_bb_width=min_bbw,
            use_macd_filter=use_macd,use_willr_filter=use_willr,
            use_atr_filter=use_atr,use_rsi5_filter=use_rsi5,
            rsi5_long_min=rsi5_l,rsi5_short_max=rsi5_s,
            min_atr_pct=min_atr,require_entry_ema_align=ema_align,
            min_confluence=min_conf)
        if sig:
            pos={'side':sig.side,'entry':sig.entry_price,'tp':sig.take_profit,'sl':sig.stop_loss}
            in_pos=True
    return trades

def stats(trades):
    if not trades: return {'n':0,'wr':0,'pnl':0,'pf':0,'dd':0}
    n=len(trades); w=sum(1 for t in trades if t['pnl']>0)
    pnl=sum(t['pnl'] for t in trades)
    gp=sum(t['pnl'] for t in trades if t['pnl']>0)
    gl=abs(sum(t['pnl'] for t in trades if t['pnl']<0))
    eq=pk=dd=0
    for t in trades: eq+=t['pnl'];pk=max(pk,eq);dd=max(dd,pk-eq)
    return {'n':n,'wr':w/n*100,'pnl':pnl,'pf':gp/gl if gl>0 else 99,'dd':dd}

def pr(label,s,base_wr):
    m=" ⭐" if s['wr']>base_wr and s['n']>=50 else ""
    print(f"  {label:50s}│ {s['n']:3d} │ WR={s['wr']:5.1f}% │ PnL={s['pnl']:+7.2f}% │ PF={s['pf']:.2f} │ DD={s['dd']:.2f}%{m}")

if __name__=="__main__":
    df_1m,df_15m=load_data()
    print("⏳ Tính indicators...")
    ef,em,es=CFG.get("ema_fast",5),CFG.get("ema_mid",10),CFG.get("ema_slow",20)
    df_1m_ind=add_indicators(df_1m,ef,em,es,20,2.0)
    df_15m_ind=add_indicators(df_15m,ef,em,es,20,2.0)

    # Base trend cache (ADX=20)
    def build_trend(adx_val=20, spread=0.15):
        tc={}
        for i in range(21,len(df_15m_ind)):
            w=df_15m_ind.iloc[:i+1]
            tc[df_15m_ind.iloc[i]['time']]=detect_trend(w,spread,min_adx=adx_val)
        return tc, np.array(sorted(tc.keys()))

    tc20,t15_20=build_trend(20)
    print("✅ Sẵn sàng\n")

    BASE={'tp_factor':1.0,'sl_factor':0.5,'min_rr':1.5,'cooldown_bars':60,
          'use_macd_filter':False,'use_willr_filter':True,'use_atr_filter':True,
          'use_rsi5_filter':True,'rsi5_long_min':57,'rsi5_short_max':45,
          'min_atr_pct':0.10,'require_entry_ema_align':False,'min_confluence':4,
          'use_session_filter':True,'skip_hours':[3,4,7],
          'min_ema_spread_entry':0,'min_bb_width':0}

    t0=time.time()
    bl=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**BASE))
    print("="*105)
    print("  BASELINE (config hiện tại)")
    print("="*105)
    pr("CURRENT",bl,999)
    bw=bl['wr']

    # ═══ 1. SESSION HOURS — tìm giờ xấu thêm ═══
    print(f"\n{'='*105}\n  1. SESSION HOURS (skip thêm giờ xấu)\n{'='*105}")
    # Test từng giờ thêm vào [3,4,7]
    for h in range(24):
        if h in [3,4,7]: continue
        sh=sorted([3,4,7,h])
        c={**BASE,'skip_hours':sh}
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
        pr(f"Skip {sh}",s,bw)

    # Test nhóm giờ xấu
    print(f"\n  --- Combos ---")
    bad_candidates = [
        [3,4,7,12,15,16], [3,4,7,15,16,20,21], [3,4,7,9,12,15,16],
        [3,4,7,6,12,15,16,20,21], [3,4,7,1,2,9,12,15,16],
        [3,4,7,2,6,12,15,16], [3,4,7,15,16],
        [3,4,7,12,16,20,21], [3,4,7,6,9,12,15,16,20,21],
    ]
    for sh in bad_candidates:
        c={**BASE,'skip_hours':sh}
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
        pr(f"Skip {sh}",s,bw)

    # ═══ 2. COOLDOWN ═══
    print(f"\n{'='*105}\n  2. COOLDOWN\n{'='*105}")
    for cd in [30,45,60,90,120,150,180,240]:
        c={**BASE,'cooldown_bars':cd}
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
        pr(f"Cooldown={cd}m",s,bw)

    # ═══ 3. ADX THRESHOLD ═══
    print(f"\n{'='*105}\n  3. ADX THRESHOLD\n{'='*105}")
    for adx in [15,20,25,30,35,40]:
        tc,t15=build_trend(adx)
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc,t15,**BASE))
        pr(f"ADX≥{adx}",s,bw)

    # ═══ 4. RSI5 FINE-TUNE ═══
    print(f"\n{'='*105}\n  4. RSI5 FINE-TUNE\n{'='*105}")
    for rl in [55,57,58,60,62,65]:
        for rs in [40,43,45,47,50]:
            c={**BASE,'rsi5_long_min':rl,'rsi5_short_max':rs}
            s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
            if s['wr']>bw and s['n']>=50:
                pr(f"RSI5 L>{rl} S<{rs}",s,bw)

    # ═══ 5. ATR THRESHOLD FINE-TUNE ═══
    print(f"\n{'='*105}\n  5. ATR THRESHOLD\n{'='*105}")
    for at in [0.06,0.08,0.10,0.12,0.15,0.18,0.20,0.25]:
        c={**BASE,'min_atr_pct':at}
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
        pr(f"ATR>{at:.2f}%",s,bw)

    # ═══ 6. TP/SL FINE-TUNE ═══
    print(f"\n{'='*105}\n  6. TP/SL FINE-TUNE\n{'='*105}")
    for tp in [0.7,0.8,0.9,1.0,1.1,1.2]:
        for sl in [0.4,0.5,0.6,0.7]:
            c={**BASE,'tp_factor':tp,'sl_factor':sl}
            s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
            pr(f"TP={tp} SL={sl} (RR={tp/sl:.1f})",s,bw)

    # ═══ 7. EMA ALIGN + SPREAD ═══
    print(f"\n{'='*105}\n  7. EMA ALIGN + SPREAD ENTRY\n{'='*105}")
    for ea in [True,False]:
        for sp in [0,0.04,0.08]:
            c={**BASE,'require_entry_ema_align':ea,'min_ema_spread_entry':sp}
            s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
            pr(f"EMA_Align={'ON' if ea else 'OFF'} Spread={sp}",s,bw)

    # ═══ 8. MACD ON with current config ═══
    print(f"\n{'='*105}\n  8. MACD ON (thêm filter)\n{'='*105}")
    for mc in [3,4,5]:
        c={**BASE,'use_macd_filter':True,'min_confluence':mc}
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
        pr(f"MACD=ON Confluence≥{mc}",s,bw)

    # ═══ 9. BB WIDTH FILTER ═══
    print(f"\n{'='*105}\n  9. BB WIDTH FILTER (loại BB squeeze)\n{'='*105}")
    for bw_th in [2,4,6,8,10,12,15]:
        c={**BASE,'min_bb_width':bw_th}
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc20,t15_20,**c))
        pr(f"BB Width≥{bw_th}",s,bw)

    # ═══ 10. EMA SPREAD 15m ═══
    print(f"\n{'='*105}\n  10. EMA SPREAD 15m\n{'='*105}")
    for sp in [0.10,0.15,0.20,0.25,0.30]:
        tc,t15=build_trend(20,sp)
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc,t15,**BASE))
        pr(f"EMA_Spread_15m={sp}",s,bw)

    # ═══ 11. BEST COMBOS ═══
    print(f"\n{'='*105}\n  11. BEST COMBOS (kết hợp params tốt nhất từ trên)\n{'='*105}")
    combos = [
        # Skip thêm giờ + cooldown
        {"label":"Skip+15,16 CD=90", **BASE, 'skip_hours':[3,4,7,15,16],'cooldown_bars':90},
        {"label":"Skip+12,15,16 CD=90", **BASE, 'skip_hours':[3,4,7,12,15,16],'cooldown_bars':90},
        {"label":"Skip+15,16,20,21 CD=90", **BASE, 'skip_hours':[3,4,7,15,16,20,21],'cooldown_bars':90},
        {"label":"Skip+12,15,16 ADX=25", **BASE, 'skip_hours':[3,4,7,12,15,16]},
        {"label":"ATR>0.12 Skip+15,16", **BASE, 'min_atr_pct':0.12,'skip_hours':[3,4,7,15,16]},
        {"label":"ATR>0.15 Skip+15,16", **BASE, 'min_atr_pct':0.15,'skip_hours':[3,4,7,15,16]},
        {"label":"RSI57/43 Skip+15,16", **BASE, 'rsi5_short_max':43,'skip_hours':[3,4,7,15,16]},
        {"label":"TP=0.8 SL=0.5 Skip+15,16", **BASE, 'tp_factor':0.8,'sl_factor':0.5,'skip_hours':[3,4,7,15,16]},
        {"label":"CD=120 Skip+15,16", **BASE, 'cooldown_bars':120,'skip_hours':[3,4,7,15,16]},
        {"label":"ATR>0.12 CD=90 Skip+15,16", **BASE, 'min_atr_pct':0.12,'cooldown_bars':90,'skip_hours':[3,4,7,15,16]},
        {"label":"MACD=ON Conf≥4 Skip+15,16", **BASE, 'use_macd_filter':True,'skip_hours':[3,4,7,15,16]},
        {"label":"BBW≥6 Skip+15,16", **BASE, 'min_bb_width':6,'skip_hours':[3,4,7,15,16]},
        {"label":"BBW≥8 ATR>0.12 Skip+15,16", **BASE, 'min_bb_width':8,'min_atr_pct':0.12,'skip_hours':[3,4,7,15,16]},
        {"label":"EMA_Align ATR>0.12 Skip+15,16", **BASE, 'require_entry_ema_align':True,'min_atr_pct':0.12,'skip_hours':[3,4,7,15,16]},
    ]
    all_results=[]
    for combo in combos:
        lab=combo.pop("label")
        # Check if need different ADX
        adx_val = combo.get('_adx', 20)
        if adx_val != 20:
            tc,t15=build_trend(adx_val)
        else:
            tc,t15=tc20,t15_20
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc,t15,**combo))
        pr(lab,s,bw)
        all_results.append((lab,s,combo))

    # ADX=25 combos
    tc25,t15_25=build_trend(25)
    adx25_combos = [
        {"label":"ADX≥25 Skip+15,16", **BASE, 'skip_hours':[3,4,7,15,16]},
        {"label":"ADX≥25 Skip+12,15,16", **BASE, 'skip_hours':[3,4,7,12,15,16]},
        {"label":"ADX≥25 ATR>0.12 Skip+15,16", **BASE, 'min_atr_pct':0.12,'skip_hours':[3,4,7,15,16]},
        {"label":"ADX≥25 CD=90 Skip+15,16", **BASE, 'cooldown_bars':90,'skip_hours':[3,4,7,15,16]},
    ]
    for combo in adx25_combos:
        lab=combo.pop("label")
        s=stats(fast_backtest(df_1m_ind,df_15m_ind,tc25,t15_25,**combo))
        pr(lab,s,bw)
        all_results.append((lab,s,combo))

    elapsed=time.time()-t0
    print(f"\n{'='*105}")
    print(f"  ✅ HOÀN TẤT — {elapsed:.0f}s")
    print(f"  BASELINE: {bl['n']} trades │ WR={bl['wr']:.1f}% │ PnL={bl['pnl']:+.2f}% │ PF={bl['pf']:.2f} │ DD={bl['dd']:.2f}%")
    print(f"{'='*105}")
