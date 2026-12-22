"""Scomposizione del look-ahead singole: pavimento prezzo di oggi contro flag su tutta la storia."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from a_singles import *
last=pd.DataFrame(P).ffill().values[-1]
med3=np.array([pd.Series(P[:,j]).dropna().tail(3).median() for j in range(N)])
floorH=np.tile((last>=20)&(med3>=20),(T,1))
flagH=np.tile([m[k].get('data_quality')!='thin_unreliable' for k in pool],(T,1))
fp=pd.DataFrame(P).rolling(3,min_periods=1).median().values;floorP=(fp>=20)&(P>=20)
flagP=np.zeros((T,N),bool)
for j in range(N):
    s=pd.Series(P[:,j]).dropna()
    if len(s)<6:continue
    ok=(s.pct_change().abs().fillna(0).cummax()<=2)&(s.cummax()/s.cummin()<=15)&(np.arange(1,len(s)+1)>=6);flagP[s.index,j]=ok.values
rc=~chase[None]
for n,U in {'floor oggi + flag oggi':floorH&flagH,'floor PIT  + flag oggi':floorP&flagH,'floor oggi + flag PIT ':floorH&flagP,'floor PIT  + flag PIT ':floorP&flagP}.items():
    for lab,w in (('tutte',U),('solo random',U&rc)):
        R=signal(w);a=nw(spread(R,3,1),3);print(f'{n} | {lab:11s} {a[0]*100:+6.2f}% t={a[1]:5.2f}')
