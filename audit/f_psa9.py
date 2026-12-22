import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from a_singles import *
B=(P>=40)&(P<=150)
for lab,U in(('senno di poi',hind),('PIT',pit),('PIT random',pit&~chase[None])):
    R=signal(U);x=[];y=[]
    for t in range(T-13):
        ix=np.flatnonzero(np.isfinite(R[t]))
        if len(ix)<50:continue
        b=ix[np.argsort(R[t,ix])][:int(len(ix)*.2)];b=b[B[t,b]];a=ix[B[t,ix]]
        if len(b)<3:continue
        f=np.clip(P[t+13]/P[t+1],0,4);net=f*.85*P[t+1]/(P[t+1]*1.05+8)-1
        x.append(np.nanmean(net[b]));y.append(np.nanmean(net[b])-np.nanmean(net[a]))
    a=nw(x,12);c=nw(y,12);print(f'{lab:13s} PSA9 40-150 EUR, 12 mesi, netto costi reali: {a[0]*100:+.1f}% (t={a[1]:.2f}) | vs tutte le carte in fascia {c[0]*100:+.1f}% (t={c[1]:.2f}) n={a[2]}')
