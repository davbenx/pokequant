import io,contextlib
from b_box import *
from fxfix import *
raw=load_price_matrix().sort_index()
def sig(D):
    s=D[[k for k in pool if k in prod]];r={}
    for k in s:
        x=s[k].dropna()
        if len(x)>=13:r[k]=(x.iloc[-1],x.iloc[-1]/x.iloc[-13]-1)
    return r
a,b=sig(raw),sig(D);lab=lambda v:'VERIFICA' if abs(v)>.8 else('BUY' if v>0 else 'SELL')
print('segnali cambiati dal cambio corretto:')
for k in a:
    if lab(a[k][1])!=lab(b[k][1]):print(f"  {m[k]['name'][:45]:45s} {a[k][1]*100:+.1f}% {lab(a[k][1])} -> {b[k][1]*100:+.1f}% {lab(b[k][1])} | {a[k][0]:.0f} -> {b[k][0]:.0f} EUR")
usd=D.copy()
import csv
fx=pd.read_csv('data_cache/eur_usd_fx.csv',parse_dates=['date']).set_index('date').eur_usd.reindex(D.index).ffill().bfill()
for d,r in NEW.items():fx[d]=r
U=D[[k for k in pool if k in prod]].mul(fx,axis=0);r=np.log(U.where(U>0)).diff().clip(-1,1).mean(axis=1)
print('indice EW box in USD, ultimi 8 mesi %',(r.tail(8)*100).round(1).values,'| in EUR corretto',((r-np.log(fx).diff()).tail(8)*100).round(1).values)
print('box senza slippage_pct in metadata:',sum(m[k].get('slippage_pct') is None for k in prod),'su',len(prod))
print('box detenuti fuori universo:',[k for k in('lost_origin_bb','fusion_strike_bb') if k not in prod])
spy={'2021-12-01':(444.3118,1.13659),'2023-12-01':(458.7910,1.10374),'2024-12-01':(572.9618,1.03522),'2026-12-01':(730.5732,1.0881)}
v=[x/y for x,y in spy.values()];print('SPY tot.return EUR CAGR dic21-dic26 %.1f%%'%(((v[-1]/v[0])**(1/5)-1)*100),'dic23-dic26 %.1f%%'%(((v[-1]/v[1])**(1/3)-1)*100))
