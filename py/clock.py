# film time <-> scene time. The scene has its own physics clock; the cut runs it faster where nothing new happens.
# cut 5: each wait between blows is chosen directly (WAIT, film seconds), so the chain drives instead of slowing as the dominoes grow.
import numpy as np, cam, chain as ch
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator
FPS=30; G=ch.T_WALLGO; D=cam.T_DIVE; H=cam.T_HOME; DN=G+ch.T_WALLFALL
def _make(t0,fr,t1=None):
    t1=t1 or cam.T_END; n=int(round((t1-t0)*960)); t=np.linspace(t0,t1,n+1); d=t[1]-t[0]; r=fr(t); return t,r,np.concatenate([[0],np.cumsum(.5*d*(1/r[1:]+1/r[:-1]))])
# the clock of cut 4, on which frames_cut4/ was rendered
_k4=([0,5.2,6.2,9.9,10.8,24,34,40,75.5,80.5,G+2.3,G+3.9,96.0,98.4,500],[1.75,1.75,1.15,1.15,1.0,1.0,1.14,1.4493425764466137,1.4493425764466137,1.05,1.0,2.35,2.35,1.0,1.0])
C4=_make(1.6186551522055788,lambda t:np.interp(t,*_k4)); f4=lambda t:float(np.interp(t,C4[0],C4[2]))
TRIM=28                                              # frames of cut 4 dropped from the head: we meet her already on her way
T0=float(np.interp(TRIM/FPS,C4[2],C4[0])); TJ=14.2   # up to here cut 4 is kept frame for frame
WAIT={8:.68,10:.62,13:.64,17:.74,20:.76,24:.76,27:.82,30:.95,32:1.10,34:1.42,35:1.75,36:2.05,37:2.50}
_w=PchipInterpolator(list(WAIT),list(WAIT.values()))
def _fr(m,d,e):
    'm scales the chain, d the dive, e when the homecoming eases back to real time'
    I=np.arange(8,38); kt=[TJ]+[ch.TI[i]+.5*ch.dT[i] for i in I]+[82.45,83.2,G+.1,G+2.5,G+3.8,96.2,98.7,DN+1.5,DN+2.9,H-1.9,H-.5,e,e+.9,500]; kr=[1.]+[m*ch.dT[i]/float(_w(i)) for i in I]+[1.35,1.22,1.25,1.12,3.7,3.7,1.,1.,d,d,2.,2.,1.,1.]; kt=np.array(kt); kr=np.array(kr)
    return lambda t:np.where(t<TJ,np.interp(t,*_k4),np.interp(t,kt,kr))
def _at(c,t): return float(np.interp(t,c[0],c[2]))*FPS
def _solve():
    'nudge the chain, the dive and the last ease so each kept stretch lands on whole frames of cut 4'
    near=lambda g,x0,w:(lambda k:brentq(lambda x:g(x)-k,x0-w,x0+w))(round(g(x0))); d,e=1.5,H+4.5
    g=lambda m:f4(101.)*FPS-_at(_make(T0,_fr(m,d,e)),101.); m=near(g,1.,.03); K2=round(g(m))
    g=lambda x:f4(H+2.)*FPS-2*_at(_make(T0,_fr(m,x,e)),H+2.)+.5; d=near(g,1.5,.12); K3=round(g(d))   # doubled stretch: every second kept frame
    g=lambda x:f4(122.)*FPS-_at(_make(T0,_fr(m,d,x)),122.); e=near(g,e,.15); K4=round(g(e)); return m,d,e,K2,K3,K4
M,DV_,EZ,K2,K3,K4=_solve(); TE=cam.T_END-4.6+3.55     # the last frame: 3.5 s after she crosses the sun
_t,_r,_f=_make(T0,_fr(M,DV_,EZ)); LEN=float(np.interp(TE,_t,_f)); NF=int(np.floor(LEN*FPS)); LEN=NF/FPS
def scene(f): return float(np.interp(f,_f,_t))
def film(t): return np.interp(t,_t,_f)
def rate(f): return float(np.interp(np.interp(f,_f,_t),_t,_r))
# the small life of the world (medusae, wings, waves, lamps) keeps its own pace while the dominoes race
TAMB=1.2; cam.RT=(_t[::48],_r[::48])
def amb(t): return float(TJ+(film(t)-film(TJ))*TAMB) if TJ<t<ch.T_WALLHIT else float(t)
def reuse(f):
    'index of the cut-4 frame that shows exactly this instant, or None'
    t=scene((f+.5)/FPS)
    if t<TJ-.02: return f+TRIM
    if 98.75<t<DN+1.45: return f+K2
    if H-.45<t<EZ-.05: j=f4(t)*FPS-.5; return int(round(j))
    if t>EZ+.95: return f+K4
    return None
if __name__=='__main__':
    print('film %.3f s, %d frames, start %.3f; chain x%.4f dive %.4f ease %.3f; shifts'%(LEN,NF,T0,M,DV_,EZ),TRIM,K2,K3,K4); F=[float(film(x)) for x in ch.TI]
    for n,t in (('push',6.55),('push2',8.),('topple',10.2),('i8',ch.TI[8]),('i15',ch.TI[15]),('i20',ch.TI[20]),('i25',ch.TI[25]),('i30',ch.TI[30]),('i35',ch.TI[35]),('i36',ch.TI[36]),('i37',ch.TI[37]),('wallhit',ch.T_WALLHIT),('pulse',ch.T_WALLHIT+ch.PUL0),('wallgo',G),('lit',G+2.62),('sun',99.24),('dive',D),('land',DN),('home',H),('open',H+5),('off',H+6.5),('eclipse',cam.T_END-4.6)): print(n,round(t,2),'->',round(float(film(t)),2))
    print('waits',[round(F[i+1]-F[i],2) for i in range(38)]); e=0; n=0
    for f in range(NF):
        j=reuse(f)
        if j is not None: n+=1; e=max(e,abs(scene((f+.5)/FPS)-float(np.interp((j+.5)/FPS,C4[2],C4[0])))); assert 0<=j<3213
    print('kept',n,'to render',NF-n,'largest scene-time error in kept frames %.2e s'%e); u=[scene((f+.5)/FPS) for f in range(NF) if reuse(f) is None]; print('to render by scene time',np.histogram(u,[0,14,34,57,82,99,113.9,130])[0])
