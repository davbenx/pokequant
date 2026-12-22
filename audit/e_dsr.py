"""DSR e bootstrap appaiato a blocchi: E5 contro PROD e contro compra-e-tieni; fascia PSA9 40-150 EUR del test forward."""
from b_box import *
from poke_quant.validation.statistical_validation import deflated_sharpe_ratio
from poke_quant.validation.trial_registry import n_trials
S=12;R={k:(lambda n:n[1:]/n[:-1]-1)(simulate(P,*V[k],lag=1,cost='real',start=S)[0]) for k in V}
nt=n_trials()+6+21
for k,r in R.items():
    x=pd.Series(r-.0025);sr=x.mean()/x.std();srlo=lo(r)/12**.5
    print(f"{k:22s} DSR({nt} trial) {deflated_sharpe_ratio(sr,nt,len(x),x.skew(),x.kurt()+3):.2f} | con Sharpe corretto Lo {deflated_sharpe_ratio(srlo,nt,len(x),x.skew(),x.kurt()+3):.2f} | P(Sharpe Lo>0) senza trial {deflated_sharpe_ratio(srlo,1,len(x),x.skew(),x.kurt()+3):.2f}")
rng=np.random.default_rng(0);n=len(r)
def boot(a,b,B=4000,L=6):
    d=[]
    for _ in range(B):
        ix=np.concatenate([np.arange(s,s+L)%n for s in rng.integers(0,n,n//L+1)])[:n];d.append((np.prod(1+a[ix])**(12/n)-np.prod(1+b[ix])**(12/n))*100)
    return np.percentile(d,[5,50,95]).round(1),round(float(np.mean(np.array(d)>0)),2)
p,e5,e1=R['PROD mom12'],R['E5 PROD uscita<-15%'],R['E1 compra e tieni']
print('CAGR E5-PROD p5/50/95',boot(e5,p));print('CAGR E1-PROD',boot(e1,p));print('CAGR E5-E1',boot(e5,e1))
for k,r in(('E5',e5),('PROD',p)):
    d=[]
    for _ in range(4000):
        ix=np.concatenate([np.arange(s,s+6)%n for s in rng.integers(0,n,n//6+1)])[:n];d.append((np.prod(1+r[ix])**(12/n)-1)*100)
    print(k,'CAGR IC90 bootstrap',np.percentile(d,[5,95]).round(1))
