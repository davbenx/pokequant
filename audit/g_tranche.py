"""Regola di vendita dello scanner settimanale (T1 18m/+70% meta', T2 30m/+150%, stop 48m) contro E1/E5. Stessi costi 'real'."""
from b_box import *
import engine2 as e
def sim(v,tranche,start=12,end=None,cash=10000.,cap=.12):
    U,en,ex,rk=v;c=e.COSTS['real'];net=1-c['fee']-c['sell'];end=end or T;q=np.zeros(N);b=np.zeros(N);d=np.full(N,-1);half=np.zeros(N,bool);nav=[]
    for t in range(start,end):
        px=np.where(np.isfinite(P[t]),P[t],0);s=t-1
        if s>=start:
            for i in np.flatnonzero((q>0)&(px>0)):
                h=t-d[i];roi=px[i]*net*q[i]/b[i]-1;f=0
                if tranche:
                    if h>=48 or (h>=30 and roi>=1.5):f=q[i]
                    elif 18<=h<30 and roi>=.7 and not half[i]:f=max(1,q[i]//2);half[i]=True
                elif ex[s,i]:f=q[i]
                if f:cash+=f*px[i]*net;b[i]*=1-f/q[i];q[i]-=f
            eq=cash+(q*px).sum()*net
            for i in sorted(np.flatnonzero((q==0)&U[s]&en[s]&~ex[s]&(px>0)),key=lambda i:-np.nan_to_num(rk[s,i],nan=-9)):
                u=px[i]*(1+c['buy'])+c['ship'];n=int(min(cash,eq*cap)//u)
                if n<1 and u<=cash and u<=eq*.35:n=1
                if n:q[i]=n;b[i]=n*u;d[i]=t;half[i]=False;cash-=n*u
        nav.append(cash+(q*px).sum()*net)
    return np.array(nav)
for lab,k,tr in(('ingresso momentum + tranche scanner','PROD mom12',True),('E5 (uscita -15%)','E5 PROD uscita<-15%',False),('PROD','PROD mom12',False)):
    s=stats(sim(V[k],tr));x=[stats(sim(V[k],tr,start=a,end=a+25))['cagr'] for a in range(6,T-24)]
    print(f"{lab:38s} CAGR {s['cagr']*100:+.1f}% Lo {s['lo']:.2f} DD {s['mdd']*100:.1f}% | 24m mediana {np.median(x)*100:+.1f}%")
