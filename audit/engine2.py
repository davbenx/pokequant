"""Motore indipendente (audit 2026-12-22). Non importa Backtester/Portfolio del repo.
Regole: decisione a t con prezzi <= t; esecuzione a t+lag; NAV a valore di liquidazione (netto costi vendita)."""
import numpy as np, pandas as pd
COSTS={ # premio acquisto, spedizione per pezzo, sconto vendita, fee, custodia annua
 'base':dict(buy=0.0,ship=2.0,sell=0.02,fee=0.05,carry=0.005),
 'real':dict(buy=0.05,ship=8.0,sell=0.10,fee=0.05,carry=0.005),
 'sev': dict(buy=0.10,ship=10.0,sell=0.15,fee=0.05,carry=0.005)}
def simulate(P,elig,entry,exit_,rank,cash0=10000.,cap=0.12,lag=1,cost='real',start=0,end=None,max_copies=None,rng=None):
    """P: array T x N (ffill); elig/entry/exit_: bool T x N; rank: float T x N (alto = prima)."""
    c=COSTS[cost]; T,N=P.shape; end=T if end is None else end
    q=np.zeros(N); basis=np.zeros(N); bdate=np.full(N,-1); cash=cash0; nav=[]; trades=[]
    net=(1-c['fee']-c['sell'])
    for t in range(start,end):
        s=t-lag
        px=np.where(np.isfinite(P[t]),P[t],0)
        if s>=start:
            for i in np.flatnonzero((q>0)&exit_[s]&(px>0)):
                pr=q[i]*px[i]*net-basis[i]*c['carry']/12*(t-bdate[i]); cash+=pr
                trades.append((i,bdate[i],t,q[i],basis[i],pr/basis[i]-1,pr-basis[i],0)); q[i]=0;basis[i]=0
            eq=cash+(q*px).sum()*net
            cand=np.flatnonzero((q==0)&elig[s]&entry[s]&~exit_[s]&(px>0))
            r=rank[s][cand] if rng is None else rng.random(len(cand))
            for i in cand[np.argsort(-np.nan_to_num(r,nan=-9),kind='stable')]:
                u=px[i]*(1+c['buy'])+c['ship']; n=int(min(cash,eq*cap)//u)
                if n<1 and u<=cash and u<=eq*0.35:n=1
                if max_copies:n=min(n,max_copies)
                if n>=1: q[i]=n;basis[i]=n*u;bdate[i]=t;cash-=n*u
        nav.append(cash+(q*px).sum()*net)
    px=np.where(np.isfinite(P[end-1]),P[end-1],0)
    for i in np.flatnonzero(q>0):
        pr=q[i]*px[i]*net-basis[i]*c['carry']/12*(end-1-bdate[i]); trades.append((i,bdate[i],end-1,q[i],basis[i],pr/basis[i]-1,pr-basis[i],1))
    return np.array(nav),pd.DataFrame(trades,columns='i b s q basis roi pnl open'.split())
def lo(r,rf=0.03,q=12):
    r=np.asarray(r)-rf/12
    if len(r)<q+2 or r.std(ddof=1)==0:return np.nan
    x=pd.Series(r);d=q+2*sum((q-k)*np.nan_to_num(x.autocorr(k)) for k in range(1,q))
    return float(r.mean()/r.std(ddof=1)*q/np.sqrt(d)) if d>0 else np.nan
def stats(nav):
    r=nav[1:]/nav[:-1]-1;y=len(r)/12
    return dict(cagr=(nav[-1]/nav[0])**(1/y)-1,sh=(r.mean()-.0025)/r.std(ddof=1)*12**.5 if r.std()>0 else np.nan,lo=lo(r),mdd=(nav/np.maximum.accumulate(nav)-1).min(),x=nav[-1]/nav[0])
def nw(x,L):
    x=np.asarray(x);x=x[np.isfinite(x)];n=len(x);e=x-x.mean();v=(e@e)/n
    for k in range(1,L+1):v+=2*(1-k/(L+1))*(e[k:]@e[:-k])/n
    return x.mean(),x.mean()/np.sqrt(v/n),n
