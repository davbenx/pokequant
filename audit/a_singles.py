"""A) fattore scarsita' singole: universo col senno di poi contro point-in-time."""
import sys,pathlib;sys.path[:0]=[str(pathlib.Path(__file__).parents[1]),str(pathlib.Path(__file__).parent)]
import numpy as np,pandas as pd
from engine2 import *
from fxfix import fix
from poke_quant.data.storage import load_metadata,load_price_matrix
from poke_quant.data.liquidity_filter import *
from poke_quant.engine.strategies.scarcity_value_factor import RARITY_RANK,_N_TIERS,EXPECTED_COPIES_PER_BOX,EXCLUDED_RARITIES
m=load_metadata();G=fix(load_price_matrix('historical_prices_graded_singles_grade9.csv').sort_index())
pool=[k for k in G if m.get(k,{}).get('type')=='single' and m[k].get('franchise') not in DEFAULT_EXCLUDED_FRANCHISES and m[k].get('language') not in DEFAULT_EXCLUDED_LANGUAGES
      and m[k].get('release_date') and m[k].get('rarity') in EXPECTED_COPIES_PER_BOX and m[k].get('rarity') not in EXCLUDED_RARITIES]
G=G[pool];P=G.where(G>0).values;T,N=P.shape
prod=set(liquid_singles_ids(m,load_price_matrix('historical_prices_graded_singles_grade9.csv')))
hind=np.tile([k in prod for k in pool],(T,1))
chase=np.array([m[k].get('selection_method')=='chase_price_filter_survivorship_biased' for k in pool])
ym=np.array([d.year*12+d.month for d in G.index]);rel=np.array([pd.Timestamp(m[k]['release_date']).year*12+pd.Timestamp(m[k]['release_date']).month for k in pool])
age=ym[:,None]-rel[None]
# affidabilita' point-in-time: salto mensile <=200%, range <=15x, >=6 osservazioni, solo dati<=t
pit=np.zeros((T,N),bool)
for j in range(N):
    s=pd.Series(P[:,j]).dropna()
    if len(s)<6:continue
    jump=s.pct_change().abs().fillna(0).cummax();rng=s.cummax()/s.cummin();n=np.arange(1,len(s)+1)
    med=s.rolling(3,min_periods=1).median();ok=(jump<=2)&(rng<=15)&(n>=6)&(med>=20)&(s>=20)
    pit[s.index,j]=ok.values
rk=np.array([RARITY_RANK[m[k]['rarity']]/_N_TIERS for k in pool]);op=np.array([m[k].get('franchise')=='one_piece' for k in pool])
promo=np.array([bool(m[k].get('is_promo')) for k in pool]);art=np.array([bool(m[k].get('artist')) for k in pool])
def signal(U):
    R=np.full((T,N),np.nan)
    for t in range(T):
        ix=np.flatnonzero(U[t]&np.isfinite(P[t])&(age[t]>=6))
        if len(ix)<20:continue
        X=np.c_[np.ones(len(ix)),rk[ix],op[ix],np.log(age[t,ix]+1.),chase[ix],promo[ix],art[ix]].astype(float);y=np.log(P[t,ix])
        R[t,ix]=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    return R
def spread(R,h,lag,nmax=None):
    out=[]
    for t in range(T-h-lag):
        ix=np.flatnonzero(np.isfinite(R[t]))
        if len(ix)<50:out.append(np.nan);continue
        o=ix[np.argsort(R[t,ix])];k=int(len(ix)*.2);b=o[:min(k,nmax or k)]
        f=P[t+lag+h]/P[t+lag]-1
        out.append(np.nanmean(np.clip(f[b],-1,3))-np.nanmean(np.clip(f[ix],-1,3)))
    return out
univ={'PROD (senno di poi)':hind,'solo flag PIT, no pavimento oggi':pit,'PIT':pit,'PIT solo random_control':pit&~chase[None],'PROD solo random_control':hind&~chase[None]}
del univ['solo flag PIT, no pavimento oggi']
print('idonee a meta/fine:',{k:(int((u[36]&np.isfinite(P[36])).sum()),int((u[-1]&np.isfinite(P[-1])).sum())) for k,u in univ.items()})
sig={k:signal(u) for k,u in univ.items()}
for k,R in sig.items():
    for h,l in ((3,0),(3,1),(12,1)):
        a=nw(spread(R,h,l),h);b=nw(spread(R,h,l,20),h);print(f'{k:28s} h={h:2d} lag={l} | quantile: {a[0]*100:+6.2f}% t={a[1]:5.2f} | top20: {b[0]*100:+6.2f}% t={b[1]:5.2f} n={b[2]}')
F=pd.DataFrame(P).ffill(limit=2).values
print('\nBacktest (3 mesi, 20 posizioni, tetto 6%)')
for k in ('PROD (senno di poi)','PIT','PIT solo random_control'):
    R=sig[k];ent=np.zeros((T,N),bool);ex=np.zeros((T,N),bool)
    for t in range(0,T,3):
        ix=np.flatnonzero(np.isfinite(R[t]))
        if len(ix)<20:continue
        o=ix[np.argsort(R[t,ix])][:min(20,max(1,int(len(ix)*.2)))];ent[t,o]=True;ex[t]=True;ex[t,o]=False
    for mc in (None,2,1):
        for cst,l in (('base',0),('real',1)):
            n,tr=simulate(F,ent,ent,ex,-np.nan_to_num(R),cap=.05,lag=l,cost=cst,start=6,max_copies=mc);s=stats(n)
            print(f"{k:26s} copie={mc} {cst:4s} CAGR {s['cagr']*100:+6.1f}% Sh {s['sh']:5.2f} Lo {s['lo']:5.2f} DD {s['mdd']*100:6.1f}% | trade {len(tr):3d} exp netta/trade {tr.roi.mean()*100:+6.1f}% mediana {tr.roi.median()*100:+6.1f}% win {(tr.roi>0).mean()*100:.0f}%")
