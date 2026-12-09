import numpy as np, chain as ch
from scipy.interpolate import PchipInterpolator, CubicSpline
SUNEL=np.radians(13.)
wa=ch.yaw[ch.N]; SUN=np.array([np.cos(wa)*np.cos(SUNEL),np.sin(SUNEL),np.sin(wa)*np.cos(SUNEL)])
_u=PchipInterpolator(np.concatenate([[ch.TI[0]-1.5],ch.TI]),np.concatenate([[0],np.arange(ch.N+1)]))
def uof(t): return float(_u(np.clip(t,ch.TI[0]-1.5,ch.TI[-1])))
def frame(u):
    h=ch.H0*np.exp(ch.LNS*u); p=ch.pos(u); a=ch.hdg(u); f=np.array([np.cos(a),0,np.sin(a)]); r=np.array([-np.sin(a),0,np.cos(a)]); return h,np.array([p.real,0,p.imag]),f,r
_fc=None
def axis_r():
    'lateral offset (units of h(38), frame 38) that puts the lens on the slab-sun axis'
    h,p,f,r=frame(38.); q=np.array([ch.p[ch.N].real,0,ch.p[ch.N].imag])-p; s=np.array([np.cos(wa),0,np.sin(wa)]); a=(q@r)/h; return a,(s@r)/(s@f),(q@f)/h
def simcam(u,off,tgt,fov=50,roll=0.):
    h,p,f,r=frame(u); up=np.array([0,1.,0]); W=lambda o:p+h*(f*o[0]+r*o[1]+up*o[2]); return look(W(off),W(tgt),h,fov,roll)
def look(pos,tgt,S,fov=50,roll=0.,lens=0.,focus=None):
    z=np.asarray(tgt,float)-pos; d=np.linalg.norm(z); z/=d; x=np.cross(z,[0,1.,0]); x/=np.linalg.norm(x); y=np.cross(x,z); c,s=np.cos(roll),np.sin(roll); return dict(pos=np.asarray(pos,float),S=S,x=x*c+y*s,y=y*c-x*s,z=z,fov=fov,lens=lens,focus=(focus or d)/S)
# ------------------------------------------------------------------ timeline
T_DIVE=ch.T_WALLGO+ch.T_WALLFALL-1.0; DIVE=12.5; T_HOME=T_DIVE+DIVE; T_END=T_HOME+15.6
_back=PchipInterpolator([T_DIVE,T_DIVE+1.5,T_DIVE+5.5,T_DIVE+9.5,T_DIVE+11.3,T_HOME],[38,36.3,24.5,9.5,2.2,0.])
def ucam(t): return uof(t) if t<=T_DIVE else float(_back(min(t,T_HOME)))
# t, off(f,r,u), tgt(f,r,u), fov, exposure
_a,_sl,_qf=axis_r(); AX=lambda f:_a+_sl*(f-_qf)          # r offset on the sun axis at forward offset f
K=[
(0.0, (-2.05,1.50,.20),(.75,-7.4,1.45),66,31),
(1.8, (-2.03,1.49,.21),(.75,-7.4,2.15),68,31),
(3.3, (-1.90,1.50,.25),(.5,-6.0,1.5),66,28),
(5.2, (-1.10,1.95,.36),(-.55,0,.36),56,24),
(7.2, (-.70,2.00,.42),(-.36,0,.36),52,20),
(10.0,(-.45,2.05,.46),(-.10,0,.42),52,18),
(12.2,(-.70,2.35,.48),(.50,0,.62),56,15),
(16.0,(-1.2,2.45,.60),(.85,0,.75),58,13),
(20.0,(-1.0,2.1,.34),(.95,0,.85),64,13),
(24.6,(-.2,2.5,.20),(.95,0,.95),68,12),
(30.0,(-1.8,2.2,1.4),(1.0,0,.70),60,11),
(36.0,(1.2,1.9,.22),(.55,0,1.0),70,9),
(43.0,(2.2,1.6,.35),(.2,0,.80),66,7.5),
(50.0,(-.6,2.9,.9),(1.0,0,.75),60,5),
(57.0,(-2.4,1.9,1.1),(1.3,0,.80),60,3.4),
(62.5,(-2.3,2.1,.95),(1.3,0,.80),62,2.2),
(67.6,(-.4,2.7,.62),(.75,0,.62),64,1.5),
(72.6,(.2,2.5,.55),(.70,0,.70),66,1.15),
(77.2,(-1.9,1.75,1.15),(1.2,.0,.70),66,.92),
(82.4,(-2.7,AX(-2.7),.56),(2.0,AX(2.),.84),64,.75),
(83.3,(-2.72,AX(-2.7),.58),(2.0,AX(2.),.80),64,.75),
(84.8,(-3.12,-.13,1.02),(-.30,-.06,-.03),66,.85),
(86.55,(-2.98,-.12,.96),(-.26,-.05,-.02),64,.85),
(87.7,(-2.72,AX(-2.72),.62),(1.8,AX(1.8),.74),66,.80),
(89.1,(-2.66,AX(-2.66),.44),(2.0,AX(2.),1.10),72,.78),
(91.0,(-2.56,AX(-2.56),.42),(2.0,AX(2.),1.12),72,.78),
(94.0,(-2.42,AX(-2.42),.44),(2.0,AX(2.),1.00),66,.76),
(97.0,(-2.30,AX(-2.30),.46),(2.0,AX(2.),.86),60,.74),
(T_DIVE,(-2.3,AX(-2.3),.46),(2.0,AX(2.),.66),60,.70),
(T_DIVE+4,(-2.2,1.0,1.0),(1.0,0,.4),64,.98),
(T_DIVE+9,(-1.6,1.8,.7),(.6,0,.3),62,1.35),
(T_HOME,(-1.60,1.25,.40),(-.50,0,.26),56,1.60),
(T_HOME+2.6,(-2.35,.42,.30),(-.30,.0,.36),52,1.40),
(T_HOME+5.4,(-2.45,.16,.26),(-.28,-.04,.44),50,1.20),
(T_HOME+7.6,(-2.50,.50,.24),(-.35,-.50,.62),54,1.0),
(T_HOME+10.4,(-2.22,1.33,.20),(.58,-6.7,2.08),64,.90),
(T_HOME+13.,(-2.07,1.49,.20),(.74,-7.35,2.24),66,.86),
(T_END,(-2.05,1.50,.20),(.75,-7.4,2.25),66,.85)]
_kt=np.array([k[0] for k in K]); _kv=np.array([[*k[1],*k[2],k[3],np.log(k[4])] for k in K]); _ks=PchipInterpolator(_kt,_kv)
def smoothed(f,t,w=.5): # gaussian-ish smoothing of the key spline so it has no velocity kinks
    o=np.array([-1.5,-1,-.5,0,.5,1,1.5])*w; g=np.exp(-.5*(o/w)**2*1.3); v=np.stack([f(np.clip(t+x,_kt[0],_kt[-1])) for x in o]); return (v*g[:,None]).sum(0)/g.sum()
def finish(c,t):
    import world
    S=c['S']; c['lens']=0.
    if t<16 or t>T_HOME-3.:
        b=world.bugstate(t)[2]+np.array([0,.0025,0]); w=np.clip((t-10.2)/1.5,0,1) if t<50 else 0.; d=np.dot(b-c['pos'],c['z'])/S; p0=ch.pos(ucam(t)+.6); d2=np.dot(np.array([p0.real,.4*S,p0.imag])-c['pos'],c['z'])/S; c['focus']=max(.2,d*(1-w)+d2*w); c['lens']=float(np.interp(t,[0,10,16,T_HOME-3,T_HOME-.5],[.016,.020,0,0,.016]))
    # weight: every strike moves the ground under the lens
    sh=np.zeros(3)
    for i in range(1,ch.N+1):
        x=t-ch.TI[i]
        if 0<x<3.5: k=ch.h[min(i,ch.N-1)]/S; T=ch.dT[i-1]; a=.0035*min(k,1.3)*np.exp(-x/(.22*T+.10))*min(1,x/.03)*np.interp(i,[0,10,24,38],[.35,.8,1.2,1.7]); f=np.interp(i,[0,38],[9.5,4.6])/(max(1.,float(np.interp(ch.TI[i],*RT))) if RT is not None else 1.); sh+=a*np.array([np.sin(x*f*6.28+i),np.sin(x*f*7.7+2*i),.6*np.sin(x*f*5.1)])
    x=t-ch.T_WALLGO-ch.T_WALLFALL
    if 0<x<4: a=.0105*np.exp(-x/.62)*min(1,x/.03); sh+=a*np.array([np.sin(x*26.+1),1.5*np.sin(x*31.),.5*np.sin(x*21.)])
    n=lambda q,s:np.sin(t*q+s)*.6+np.sin(t*q*1.73+s*2.1)*.4
    sh+=np.array([n(.9,1),n(1.1,4),.5*n(.7,2)])*.0016
    ax,ay,az=sh; z=c['z']+c['x']*ax+c['y']*ay; z/=np.linalg.norm(z); x=c['x']+c['y']*az; x=x-z*(x@z); x/=np.linalg.norm(x); c['z']=z; c['x']=x; c['y']=np.cross(x,z)
_gc={}; RT=None   # RT: (scene time, film rate), set by clock.py, so the shake keeps its pitch when the film runs fast
_G=None
def raw(t): v=smoothed(_ks,t); return simcam(ucam(t),v[:3],v[3:6],v[6]),v
def groundt(t):
    'terrain height under the lens, tabulated once'
    global _G
    if _G is None:
        import terrain as te; T=np.arange(0,T_END+.2,1/90.); p=np.array([raw(x)[0]['pos'] for x in T]); _G=(T,te.hz(p[:,0],p[:,2]),np.array([raw(x)[0]['S'] for x in T]))
    return float(np.interp(t,_G[0],_G[1]/_G[2]))
def base(t):
    c,v=raw(t); S=c['S']; g=(groundt(t)+.07)*S; d=(c['pos'][1]-g)/(.05*S); c['pos'][1]=g+.05*S*np.logaddexp(0,d) if d<20 else c['pos'][1]; c['exp']=float(np.exp(v[7])); c['lens']=0.; return c
def at(t): c=base(t); finish(c,t); return c

def day(t): return float(np.clip((t-(T_DIVE-2.5))/4.,0,1))
def dayplane(t):
    'height (m) of the last pool of night around her; <0 = gone'
    if t<T_DIVE+2: return -1.
    return float(ch.H0*np.interp(t,[T_HOME-.6,T_HOME+.6,T_HOME+3.9,T_HOME+4.2],[3.2,2.0,.02,-1])) if t<T_HOME+3.9 else -1.
