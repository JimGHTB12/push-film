import numpy as np, rt, scene, cam, time, math
from PIL import Image
def defaults(P):
    P.maxd=4; P.sunE=9.; rt.v3(P.sun,cam.SUN); P.sunAng=.012; P.night=1.; P.fogS=.05; P.fogH=.25; rt.v3(P.fogC,(.9,.95,1.)); P.shadePlane=-1; P.planetR=2.4e6; P.amb=.004; P.clampv=2.; P.exposure=14.
    u=P.ux; u[0]=1.; u[1]=1.; u[2]=400.; u[3]=1.; u[4]=1.; u[5]=24.; u[6]=1.; u[7]=.35; u[8]=3.; u[9]=.004; u[10]=1.
def grade(P,t):
    import cam, chain as ch
    v=cam.at(t); E=v['exp']; k=13./E; day=cam.day(t); n=1-day; u=P.ux; u[0]=k*(1-.97*day); u[1]=.17*k*(1-.93*day); u[4]=.30*k*(1-.97*day); u[6]=.30*k*(1-.75*day)*float(np.interp(t,[0,9,14],[1.9,1.5,1.])); u[8]=2.6*k*(1-.96*day); u[11]=.36*k*(1-.95*day); u[9]=.004*k; u[10]=k**.75*(1+1.6*day)*float(np.interp(t,[0,14,24,60],[1.2,1.2,1.35,1.5])); u[13]=float(np.interp(t,[0,56,70,98.8,100.4],[.5,.5,.30,.30,.015]))*k*n; u[14]=.50; u[16]=float(np.interp(t,[0,12,22,56,66,cam.T_DIVE-1,cam.T_DIVE+4,cam.T_DIVE+9,cam.T_HOME-1,cam.T_HOME+5,cam.T_HOME+8.5],[.17,.22,1,1,.8,.8,1.1,1.5,2.4,2.3,1.0])); u[15]=14.; P.cloud=float(np.clip((t-56)/7,0,1)) if t<cam.T_DIVE else (1. if v['S']>1200 else 0.); P.exposure=E; P.night=1.
    u[17]=float(np.interp(t,[0,50,64],[24000,20000,9000])); u[18]=float(np.interp(t,[0,10,20,50,64,cam.T_DIVE,cam.T_DIVE+4],[2.6,2.4,1.5,1.5,2.0,2.0,1.25])); u[19]=float(np.interp(t,[0,50,64,cam.T_DIVE,cam.T_DIVE+3],[3.,2.5,2.2,2.2,0.]))+6.*float(np.interp(t,[98.8,100.6,cam.T_DIVE+1,cam.T_DIVE+3.5],[0,1,1,0])); u[20]=.035*k*(1-day)
    ci=ch.N if t>ch.TI[ch.N] else max(int(cam.uof(t)),1); x=(t-ch.TI[ci])/ch.dT[min(ci,ch.N-1)]; q=ch.p[ci]; u[21]=q.real; u[22]=q.imag; u[23]=float(ch.h[min(ci,ch.N-1)]*(.30+.75*x)) if ci>=33 and x>0 else 0.; u[24]=float(np.exp(-x*.55)*min(1,x*6)) if x>0 else 0.
    x=t-ch.T_WALLGO-ch.T_WALLFALL   # the slab comes down: a wall of cloud runs out over the sea and under the lens
    if 0<x<3.2: q=ch.p[ch.N]+.45*ch.h[ch.N]*np.exp(1j*ch.yaw[ch.N]); u[21]=q.real; u[22]=q.imag; u[23]=float(ch.h[ch.N]*(.34+2.4*(1-np.exp(-x/2.0)))); u[24]=2.+float(min(1,x/.10)*np.interp(x,[0,1.2,2.8],[1.25,1.,0.]))
    S=v['S']; P.fogS=.05; P.fogH=min(.25,420./S); w=float(np.interp(t,[0,9,16],[1,1,0])); rt.v3(P.fogC,(.9-.28*w,.95-.10*w,1.+.10*w))   # mist is never taller than a real 420 m
    u[25]=float(np.interp(t,[88,93,98.5,cam.T_DIVE+1,cam.T_DIVE+5],[.0,1.6,3.4,2.4,0.]))   # corona: rises over the slab before the sun does
    u[2]=400. if t>98.4 else 0.   # the lens rises above the slab's shadow in the silence: no sun until the slab reveals it
    u[27]=float(np.interp(t,[0,10,20,40,56],[.40,.40,.10,.10,1.]))   # how gold the glow around the hidden sun is
    u[26]=float(np.interp(t,[cam.T_HOME+4.8,cam.T_HOME+5.8],[0,1]))*.30   # sun through her wings
    u[12]=float(np.exp(np.interp(t,[58,62.5,84,90],np.log([1e3,.16,.16,1e3])))) if 58<t<90 else 0.   # off the slab's axis the sea would mirror a sun we have not been given yet: hold it to a sheen
    u[28]=3.2*scene.crackglow(t)
    if 61.3<t<=64.36: q=(t-61.3)/3.06; u[26]=-(q*q*(3-2*q))
    if 64.36<t<67.7: q=(t-64.36)/3.34; u[26]=-(1-q*q*(3-2*q))   # the lens leaves the slab's shadow here: bring the lit air on its side up over two seconds instead of one frame
    d=cam.dayplane(t); P.shadePlane=d
def tonemap(c): # ACES fitted (Hill)
    a=np.array([[.59719,.35458,.04823],[.07600,.90834,.01566],[.02840,.13383,.83777]]); b=np.array([[1.60475,-.53108,-.07367],[-.10208,1.10813,-.00605],[-.00327,-.07276,1.07602]]); v=c@a.T; v=(v*(v+.0245786)-.000090537)/(v*(.983729*v+.4329510)+.238081); return np.clip(v@b.T,0,1)
def motion(t,shutter,w=1920,h=1080):
    'largest screen travel (pixels) of mid-distance points while the shutter is open'
    a,b=cam.at(t-shutter/2),cam.at(t+shutter/2); m=0.
    def pr(c,X): q=(X-c['pos'])/c['S']; z=q@c['z']; return np.array([q@c['x'],q@c['y']])/max(z,.05)/math.tan(math.radians(c['fov']/2))*w/2
    for D in (.8,2.,6.):
        for sx,sy in ((0,0),(-.8,-.6),(.8,-.6),(-.8,.6),(.8,.6)):
            f=math.tan(math.radians(a['fov']/2)); X=a['pos']+(a['z']+a['x']*sx*f+a['y']*sy*f*h/w)*D*a['S']; m=max(m,float(np.abs(pr(b,X)-pr(a,X)).max()))
    return m
def subs(t,shutter,lo=6,hi=32):
    n=int(np.clip(motion(t,shutter)/9.,lo,hi)); return max(n,32) if t>cam.T_HOME+4.9 and t<cam.T_END else n
def soft(u,r=.45):
    'shutter that opens and closes over time: inverse CDF of a trapezoid, width 1+r, ramps r'
    v=min(u,1-u); x=math.sqrt(2*v*r) if v<r/2 else v+r/2; x-=(1+r)/2; return x if u<=.5 else -x
def render(W,film,t,camf,spp=32,sub=1,shutter=1/60.,exp=None,win=None,seed=None):
    import clock; P=W.P; film.clear(); P.time=clock.amb(t); P.frame=int(round(t*60)) if seed is None else seed; s0=0; P.ux[29],P.ux[30]=(win[:2] if win else (0,0)); lw,lh=(win[2:] if win else (film.w,film.h)); mv=callable(camf)
    for k in range(sub):
        e0,e1=soft(k/sub),soft((k+1)/sub); tt=t+shutter*(e0+e1)/2; dt=shutter*(e1-e0)/2; c=camf(tt) if mv else camf; S=c['S']; P.S=S; P.camx,P.camy,P.camz=c['pos']; rt.v3(P.cx,c['x']); rt.v3(P.cy,c['y']); rt.v3(P.cz,c['z']); P.fovx=math.tan(math.radians(c['fov']/2)); P.fovy=P.fovx*film.h/film.w; P.lens=c['lens']; P.focus=c['focus']
        if mv: a,b=camf(tt-dt),camf(tt+dt); rt.v3(P.mp,(b['pos']-a['pos'])/S); rt.v3(P.mx,b['x']-a['x']); rt.v3(P.my,b['y']-a['y']); rt.v3(P.mz,b['z']-a['z'])
        else: [rt.v3(q,(0,0,0)) for q in (P.mp,P.mx,P.my,P.mz)]
        W.setup(tt,c,film)
        if k==0: rt.L.rt_launch(1,512,256)
        P.spp=spp//sub; P.sample0=s0; rt.L.rt_launch(0,lw,lh); s0+=P.spp
    if win: return None
    a=film.get(0); return a[...,:3]/a[...,3:]
def save_(c,fn,exp=14.): Image.fromarray((tonemap(np.maximum(c*exp,0))**(1/2.2)*255+.5).astype(np.uint8)).save(fn)

def sunvis(W,F,c,hdr):
    """how much of the sun disc the finished frame actually shows"""
    import post; p=post.sunpos(c,F.w,F.h,cam.SUN)
    if p is None: return None
    x,y=p; r=max(2,int(W.P.sunAng/W.P.fovx*F.w*.5*.9)); x0,x1,y0,y1=int(x)-r,int(x)+r+1,int(y)-r,int(y)+r+1
    if x1<0 or y1<0 or x0>=F.w or y0>=F.h: return None
    q=hdr[max(y0,0):max(y1,0),max(x0,0):max(x1,0),0]
    return (x,y,float((np.minimum(q,W.P.ux[2])).sum()/(W.P.ux[2]*3.1416*r*r))) if q.size else None
def final(W,F,t,hdr,frame=0):
    import post; c=cam.at(t); sv=sunvis(W,F,c,hdr); return post.finish(hdr,c['exp'],t,cam.day(t),sv,frame)
