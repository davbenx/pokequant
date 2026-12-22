"""Placebo equo, plateau E5, premio d'acquisto, tasse, vincoli live."""
from b_box import *
import engine2 as e
S=12;run=lambda v,**k:simulate(P,*v,**{**dict(lag=1,cost='real',start=S),**k})
f=lambda s:f"CAGR {s['cagr']*100:+6.1f}% Lo {s['lo']:5.2f} DD {s['mdd']*100:6.1f}%"
print('1) placebo equi (200 ordini casuali)')
for n,k in(('E1 compra e tieni ordine casuale','E1 compra e tieni'),('PROD ordine casuale','PROD mom12'),('E5 ordine casuale','E5 PROD uscita<-15%')):
    x=pd.DataFrame([stats(run(V[k],rng=np.random.default_rng(i))[0]) for i in range(200)]);p=stats(run(V[k])[0])
    print(f"  {n:34s} CAGR p10/50/90 {x.cagr.quantile(.1)*100:.1f}/{x.cagr.median()*100:.1f}/{x.cagr.quantile(.9)*100:.1f}% Lo med {x.lo.median():.2f} DD med {x.mdd.median()*100:.1f}% | ordine del modello {f(p)}")
    if k.startswith('E1'):bh=x
for k in('PROD mom12','E5 PROD uscita<-15%'):
    p=stats(run(V[k])[0]);print(f"  {k} batte il compra-e-tieni casuale: CAGR {np.mean(bh.cagr<p['cagr'])*100:.0f}% Lo {np.mean(bh.lo<p['lo'])*100:.0f}% DD {np.mean(bh.mdd<p['mdd'])*100:.0f}%")
print('2) plateau uscita (mai / soglia) x lookback, costi real; mediana e p10 24m, quota partenze in cui batte PROD')
def st24(v):return np.array([stats(run(v,start=s,end=s+25)[0])['cagr'] for s in range(6,T-24)])
b24=st24(V['PROD mom12'])
for L in(6,9,12):
    ML=np.full((T,N),np.nan);ML[L:]=P[L:]/P[:-L]-1
    for th in(0,-.05,-.10,-.15,-.20,-.30,-9):
        v=(UP,(ML>0)&capok,np.nan_to_num(ML,nan=1)<=th,ML);s=stats(run(v)[0]);x=st24(v);n,tr=run(v)
        print(f"  L={L:2d} uscita {th:5.2f}: {f(s)} | 24m p10 {np.percentile(x,10)*100:+5.1f} med {np.median(x)*100:+5.1f} batte PROD {np.mean(x>b24+1e-9)*100:3.0f}% | trade {len(tr)}")
print("3) premio pagato sopra il prezzo guida (vendita -10%): CAGR PROD / E5 / E1")
o=dict(e.COSTS['real'])
for b in(0,.05,.10,.15,.20,.30,.50):
    e.COSTS['real']['buy']=b;print(f"  +{b*100:.0f}%:",*['%.1f%%'%(stats(run(V[k])[0])['cagr']*100) for k in('PROD mom12','E5 PROD uscita<-15%','E1 compra e tieni')])
e.COSTS['real'].update(o)
print('4) vincolo live |mom|>80% non comprare; tetto 2 e 4 copie; senza boom 2025; tasse 35% su plusvalenze per trade')
for k in('PROD mom12','E5 PROD uscita<-15%','E1 compra e tieni'):
    u,en,ex,rk=V[k];s1=stats(run((u,en&~(np.abs(np.nan_to_num(M))>.8),ex,rk))[0]);s2=stats(run(V[k],max_copies=2)[0]);s4=stats(run(V[k],max_copies=4)[0]);s3=stats(run(V[k],end=49)[0])
    n,tr=run(V[k]);tax=.35*tr.pnl.clip(lower=0).sum();y=(len(n)-1)/12
    print(f"  {k:20s} cap80 {f(s1)} | 2 copie {f(s2)} | 4 copie {f(s4)} | fino a dic-2024 {f(s3)} | dopo IRPEF 35% CAGR {(((n[-1]-tax)/n[0])**(1/y)-1)*100:.1f}%")
print('5) concentrazione: togliendo i migliori k box dall universo')
for k in('PROD mom12','E5 PROD uscita<-15%','E1 compra e tieni'):
    u,en,ex,rk=V[k];n,tr=run(V[k]);g=tr.groupby('i').pnl.sum().sort_values(ascending=False);o=[]
    for q in(1,2,3):
        w=u.copy();w[:,g.index[:q]]=False;o.append('%.1f%%'%(stats(run((w,en,ex,rk))[0])['cagr']*100))
    print(f"  {k:20s} senza top1/2/3: {o} | top: {[pool[i] for i in g.index[:3]]}")
