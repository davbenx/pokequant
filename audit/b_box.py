"""B/C/D/E) box: edge di timing, placebo, partenze, costi, candidati."""
import sys,pathlib;sys.path[:0]=[str(pathlib.Path(__file__).parents[1]),str(pathlib.Path(__file__).parent)]
import numpy as np,pandas as pd
from engine2 import *
from fxfix import fix
from poke_quant.data.storage import load_metadata,load_price_matrix
from poke_quant.data.liquidity_filter import *
from poke_quant.data.point_in_time import sealed_candidate_pool,pit_sealed_eligible
m=load_metadata();D=fix(load_price_matrix().sort_index());pool=sealed_candidate_pool(m,D)
G=D[pool];G=G.where(G>0);P=G.values;T,N=P.shape;dates=G.index
prod=set(liquid_sealed_ids(m,D));UH=np.tile([k in prod for k in pool],(T,1))&np.isfinite(P)
UP=np.zeros((T,N),bool)
for t,d in enumerate(dates):
    e=pit_sealed_eligible(m,D,d,pool);UP[t]=[k in e for k in pool]
UP&=np.isfinite(P)
ym=lambda d:d.year*12+d.month
age=np.array([ym(d) for d in dates])[:,None]-np.array([ym(pd.Timestamp(m[k]['release_date'])) for k in pool])[None]
msrp=np.array([m[k].get('msrp') or np.nan for k in pool],float);ratio=P/msrp
M=np.full((T,N),np.nan);M[12:]=P[12:]/P[:-12]-1
capok=~(ratio>MAX_PRICE_TO_MSRP_RATIO)
no=np.zeros((T,N),bool);yes=~no;zero=np.zeros((T,N))
def held_age(n):return age>=n
V={'PROD mom12':(UP,(M>0)&capok,np.nan_to_num(M,nan=1)<=0,M),
 'E1 compra e tieni':(UP,capok,no,zero),
 'E2 eta 6-24, esci 60m':(UP,(age>=6)&(age<=24),age>=60,zero),
 'E3 <=2x MSRP eta>=6':(UP,(ratio<=2)&(age>=6),no,-np.nan_to_num(ratio,nan=9)),
 'E4 E3+mom>0':(UP,(ratio<=2)&(age>=6)&(M>0),no,M),
 'E5 PROD uscita<-15%':(UP,(M>0)&capok,np.nan_to_num(M,nan=1)<=-.15,M)}
if __name__=='__main__':
    print('universo hind/PIT per data',[(str(dates[t])[:7],int(UH[t].sum()),int(UP[t].sum())) for t in range(6,T,11)])
    f1=np.full((T,N),np.nan);f1[:-2]=P[2:]/P[1:-1]-1
    f6=np.full((T,N),np.nan);f6[:-7]=P[7:]/P[1:-6]-1
    print('\nB) mom>0 meno mom<=0, ingresso t+1')
    for lab,U in(('hind',UH),('PIT',UP)):
        for h,f in((1,f1),(6,f6)):
            x=[];ic=[]
            for t in range(T):
                ok=U[t]&np.isfinite(M[t])&np.isfinite(f[t]);a=ok&(M[t]>0);b=ok&(M[t]<=0)
                x.append(np.clip(f[t,a],-1,3).mean()-np.clip(f[t,b],-1,3).mean() if a.sum()>=3 and b.sum()>=3 else np.nan)
                ic.append(pd.Series(M[t,ok]).corr(pd.Series(f[t,ok]),method='spearman') if ok.sum()>=8 else np.nan)
            a=nw(x,h);b=nw(ic,h);print(f'{lab:5s} fwd{h}m diff {a[0]*100:+5.2f}% t={a[1]:5.2f} n={a[2]} | IC rank {b[0]:+.3f} t={b[1]:5.2f}')
    print('\nD/E) universo PIT, avvio 2021-12');s0=12
    nv={}
    for k,v in list(V.items())+[('PROD universo hindsight',(UH,)+V['PROD mom12'][1:])]:
        for cst,l in(('base',0),('real',1),('sev',1)):
            n,tr=simulate(P,*v,lag=l,cost=cst,start=s0);s=stats(n);h=len(n)//2;a,b=stats(n[:h+1]),stats(n[h:]);nv[k,cst]=n
            top=tr.pnl.nlargest(3).sum()/tr.pnl.sum() if tr.pnl.sum()>0 else np.nan
            print(f"{k:24s} {cst:4s} CAGR {s['cagr']*100:+6.1f}% Sh {s['sh']:5.2f} Lo {s['lo']:5.2f} DD {s['mdd']*100:6.1f}% H1 {a['cagr']*100:+6.1f}% H2 {b['cagr']*100:+6.1f}% | n={len(tr):3d} exp {tr.roi.mean()*100:+6.1f}% med {tr.roi.median()*100:+6.1f}% win {(tr.roi>0).mean()*100:3.0f}% top3={top*100:3.0f}% pnl")
    print('\nB2) placebo: stesso motore, momentum permutato tra i box idonei a ogni data (persistente per box)')
    v=V['PROD mom12'];base=stats(simulate(P,*v,lag=1,cost='real',start=s0)[0]);rs=[];rng=np.random.default_rng(1)
    for _ in range(500):
        Mp=np.full((T,N),np.nan);perm=rng.permutation(N)
        # riassegna l'intera traiettoria di momentum di un box a un altro
        Mp=M[:,perm];s=stats(simulate(P,UP,(Mp>0)&capok,np.nan_to_num(Mp,nan=1)<=0,Mp,lag=1,cost='real',start=s0)[0]);rs.append((s['cagr'],s['lo'],s['mdd']))
    rs=np.array(rs);print('PROD CAGR %.1f%% Lo %.2f DD %.1f%%'%(base['cagr']*100,base['lo'],base['mdd']*100),'| percentile vs placebo CAGR %.0f Lo %.0f DD %.0f'%tuple(100*np.mean(rs[:,i]<[base['cagr'],base['lo'],base['mdd']][i]) for i in range(3)),'| placebo mediana CAGR %.1f%% Lo %.2f DD %.1f%%'%(np.median(rs[:,0])*100,np.median(rs[:,1]),np.median(rs[:,2])*100))
    print('\nC) partenze: orizzonte 24 mesi, ogni mese di avvio; costi real')
    for k,v in V.items():
        x=np.array([stats(simulate(P,*v,lag=1,cost='real',start=s,end=s+25)[0])['cagr'] for s in range(6,T-24)]);y=np.array([stats(simulate(P,*v,lag=1,cost='real',start=s)[0])['cagr'] for s in range(6,T-12)])
        half=len(x)//2
        print(f"{k:24s} 24m: peggiore {x.min()*100:+6.1f}% p10 {np.percentile(x,10)*100:+6.1f}% mediana {np.median(x)*100:+6.1f}% migliore {x.max()*100:+6.1f}% perdita {np.mean(x<0)*100:3.0f}% | avvii 1a meta' {np.median(x[:half])*100:+6.1f}% 2a {np.median(x[half:])*100:+6.1f}% | a oggi: min {y.min()*100:+6.1f}% med {np.median(y)*100:+6.1f}%")
    print('\nCapitale iniziale (real)')
    for k in('PROD mom12','E1 compra e tieni','E3 <=2x MSRP eta>=6'):
        print(k,{c:'%.1f%%/DD%.0f'%(stats(simulate(P,*V[k],lag=1,cost='real',start=s0,cash0=c)[0])['cagr']*100,stats(simulate(P,*V[k],lag=1,cost='real',start=s0,cash0=c)[0])['mdd']*100) for c in(2000,5000,10000,25000)})
    print('\nIndice EW box PIT (log, per anno) e ultimi 12 mesi');lr=np.log(pd.DataFrame(P)).diff().where(pd.DataFrame(UP).shift(1,fill_value=False)).clip(-1,1).mean(axis=1);lr.index=dates
    print((lr.groupby(lr.index.year).sum()*100).round(1).to_dict());print((lr.tail(12)*100).round(1).values)
