import numpy as np, time, sys, os
import rt, chain as ch, terrain as te
from rt import P
def rbox(nx=24,ny=96,nz=48,rad=.012,disp=0.,seed=0):
    """rounded domino body, units of h, pivot at front bottom edge"""
    sz=np.array([ch.TH,1.,ch.W]); V=[];I=[];N=[]; off=0
    for ax in range(3):
        for sgn in (-1,1):
            a,b=[k for k in range(3) if k!=ax]; nn=(nx,ny,nz); ga=np.linspace(-1,1,nn[a]+1); gb=np.linspace(-1,1,nn[b]+1); A,B=np.meshgrid(ga,gb,indexing='ij'); q=np.zeros(A.shape+(3,)); q[...,ax]=sgn; q[...,a]=A; q[...,b]=B; q=q*sz/2
            inn=np.clip(q,-(sz/2-rad),sz/2-rad); d=q-inn; L=np.linalg.norm(d,axis=-1,keepdims=True); n=d/np.maximum(L,1e-12); pp=inn+n*rad
            i0=np.arange(nn[a])[:,None]*(nn[b]+1)+np.arange(nn[b])[None]; i0=i0.ravel(); i1=i0+1;i2=i0+nn[b]+1;i3=i2+1; t=np.concatenate([np.stack([i0,i2,i1],1),np.stack([i1,i2,i3],1)]); flip=(sgn>0)==(ax==1)
            if flip: t=t[:,::-1]
            V.append(pp.reshape(-1,3)); N.append(n.reshape(-1,3)); I.append(t+off); off+=len(V[-1])
    V=np.concatenate(V);N=np.concatenate(N);I=np.concatenate(I); V=V+np.array([-ch.TH/2,.5,0]); return V,I,N
def style(i): return 0 if i<7 else 1 if i<14 else 2 if i<20 else 3 if i<27 else 4 if i<33 else 5 if i<ch.N else 6
KEY=.055; FILL=2.2
class World:
    def __init__(s,quality=1,bands=range(-20,47)):
        t0=time.time(); rt.init(); s.P=rt.P; s.bg={}; s.P.noise3=noise_tex()
        for i in bands:
            q=quality if i<=39 else .5; v,ix,n,c,hb=te.band(i,int(3072*q),int(384*q)); g=rt.mesh(v,ix,n,c,1,0,hb); a=rt.insts(1); a['xf'][0]=np.eye(4)[:3]; a['kind']=0; a['id']=g; s.bg.setdefault(i,[]).append(a)
        v,ix,n=rbox(); s.body=rt.mesh(v,ix,n,None,3); s.domgroup=[None]*(ch.N+1)
        s.lampl=[]; s.extra=[]  # extra: dynamic callbacks(t)->list of (kind,id,M 3x4 metres double,uid,mask)
        s.dp=np.zeros(ch.N+1,rt.DOMP); s.dp['h']=ch.h; s.dp['style']=[style(i) for i in range(ch.N+1)]; s.dp['seed']=np.random.RandomState(3).rand(ch.N+1); s.dp['bot']=ch.NP[:ch.N+1]; s.dp['top']=ch.NP[1:ch.N+1]+[0]; s.dp['bot'][ch.N]=0; s.dp['wet']=.6
        print('world base',round(time.time()-t0,1),'s',rt.NT[0]/1e6,'Mtri',rt.L.rt_bytes()/1e9,'GB')
    def add(s,i,arr): s.bg.setdefault(i,[]).append(arr)
    def finish(s):
        s.bgroup={i:rt.group(np.concatenate(l)) for i,l in s.bg.items()}; s.mklamps(); print('finished: unique Mtri',rt.NT[0]/1e6,'instanced Gtri',sum(rt.TRI[(1,g)] for g in s.bgroup.values())/1e9,'mem GB',rt.L.rt_bytes()/1e9)
    def mklamps(s):
        P=s.P
        if not s.lampl: P.nlamps=0; return
        L=np.concatenate(s.lampl); r=np.hypot(L['p'][:,0].astype(float),L['p'][:,2]); drho=.085; rho0=np.log(1e-4); nrho=int((np.log(5e5)-rho0)/drho)+1; naz=80
        a=np.clip(((np.log(r+1e-6)-rho0)/drho).astype(int),0,nrho-1); b=np.floor(np.arctan2(L['p'][:,2],L['p'][:,0])/(2*np.pi)*naz).astype(int)%naz; k=a*naz+b; o=np.argsort(k,kind='stable'); L=L[o]; k=k[o]; cnt=np.bincount(k,minlength=nrho*naz); st=np.concatenate([[0],np.cumsum(cnt)[:-1]]); cells=np.stack([st,cnt],1).astype(np.uint32)
        d=rt.L.rt_alloc(L.nbytes); rt.put(d,L); e=rt.L.rt_alloc(cells.nbytes); rt.put(e,cells); P.lamps=d; P.cells=e; P.nrho=nrho; P.naz=naz; P.rho0=rho0; P.drho=drho; P.nlamps=len(L); print('lamps',len(L),'max cell',cnt.max())
    def domM(s,i,th):
        """3x4 metres matrix (double) of domino i at angle th"""
        a=ch.yaw[i]; f=np.array([np.cos(a),0,np.sin(a)]); up=np.array([0,1.,0]); rgt=np.cross(f,up); c,sn=np.cos(th),np.sin(th); X=f*c-up*sn; Y=f*sn+up*c; Z=np.cross(X,Y); M=np.zeros((3,4)); M[:,0]=X;M[:,1]=Y;M[:,2]=Z; M[:,:3]*=ch.h[i]; p=ch.p[i]; M[:,3]=[p.real,-abs(p)**2/(2*te.PLR),p.imag]; return M
    def setup(s,t,cam,film):
        """build top level + lights for time t. cam: dict pos(double3 m), S"""
        P=s.P; S=cam['S']; cp=cam['pos']; th=ch.angles(t); L=[]
        def push(kind,id,M,uid=0,mask=255):
            A=np.zeros((3,4)); A[:,:3]=M[:,:3]/S; A[:,3]=(M[:,3]-cp)/S; L.append((A,kind,id,uid,mask))
        for i,g in s.bgroup.items():
            hb=ch.H0*ch.RS**i
            if hb*1.5/S<cam.get('cull',2e-4): continue
            M=np.zeros((3,4)); M[:,:3]=np.eye(3)*hb; push(1,g,M)
        discs=[]
        for i in range(ch.N+1):
            lit=np.clip((t-ch.TI[i])/.06,0,1) if i<ch.N else 0.; fl=1+2.2*np.exp(-max(t-ch.TI[i],0)*2.5/ max(ch.dT[min(i,ch.N-1)],.4)) if lit>0 else 0
            fl*=pulse(i,t); s.dp['lit'][i]=lit*fl if i<ch.N else climb(t); dy=camdays(t); s.dp['age'][i]=dy+(1-dy)/(1+max(ch.h[i]/S-3,0)/18)**.42
            if ch.h[i]/S<1e-3: continue
            M=s.domM(i,th[i]); 
            if s.domgroup[i] is not None: push(1,s.domgroup[i],M,i)
            else: push(0,s.body,M,i)
            if lit>0 and ch.h[i]/S>.06:
                R=M[:,:3]/ch.h[i]
                for fx,nx in ((0.,1.),(-ch.TH,-1.)):
                    for hy,n in ((.25,s.dp['bot'][i]),(.75,s.dp['top'][i])):
                        for c in pips(n): q=M[:,:3]@np.array([fx+nx*.002,hy+c[1],c[0]])+M[:,3]; discs.append((((q-cp)/S),.052*ch.h[i]/S,R[:,0]*nx,1.,np.array([1.,.56,.15])*(P.ux[8]*lit*fl)))
        kw=float(np.interp(t,[0,10.5,13.5],[1,1,0]))
        if kw>0:   # the fungi overhead: two soft glows that let us see her work
            import cam as _c
            h,p0,f,r=_c.frame(0); U=lambda o:p0+h*(f*o[0]+r*o[1]+np.array([0,1.,0])*o[2]); tg=U((-.8,0,.3))
            import world as _w
            bo=float(np.interp(t,[0,9.2,10.8],[1,1,0])); tg=_w.bugstate(t)[2]+np.array([0,.45*h,0]) if bo>0 else tg; tg=tg*bo+U((-.8,0,.3))*(1-bo)
            for o,rad,col,k in (((-1.9,2.6,2.5),.85,(.60,.84,1.),1+1.5*bo),((-3.2,-1.9,1.5),.55,(1.,.62,.30),1+6.*bo)):
                q=U(o); n=tg-q; n/=np.linalg.norm(n); discs.append(((q-cp)/S,rad*h/S,n,1.,np.array(col)*(k*kw*KEY*P.ux[8])))
        import cam as _c
        fw=float(np.interp(t,[_c.T_HOME+3.2,_c.T_HOME+5.2,_c.T_HOME+8.2,_c.T_HOME+9.6],[0,1,1,0]))
        if fw>0:   # morning bounced off the pale mushrooms behind us: she stays red while we turn into the sun
            import world as _w
            b=_w.bugstate(t)[2]+np.array([0,.004,0]); d=np.linalg.norm(b-cp); q=cp+cam['x']*d*.45+cam['y']*d*.10-cam['z']*d*.15; n=b-q; n/=np.linalg.norm(n); discs.append(((q-cp)/S,.55*d/S,n,1.,np.array([1.,.80,.62])*(fw*FILL/cam['exp'])))
        sp=spark(t)
        if sp is not None:   # the second push, as light on the sea and the clouds
            q,sz,br=sp; up=np.array([0,1.,0]); discs.append(((q+up*sz*9-cp)/S,sz*6/S,-up,1.,np.array([1.,.60,.20])*(br*8*min(1.,.0046*S/sz)**1.4*P.ux[8])))
        cl=climb(t); g=crackglow(t)
        if cl>0 and g>0:   # the split slab lights the clouds at its foot
            M=s.domM(ch.N,th[ch.N]); R=M[:,:3]/ch.h[ch.N]
            for y in (.12,.30,.50,.72):
                a=float(np.clip((cl-y)*3,0,1))
                if a>0: q=M[:,:3]@np.array([-ch.TH-.004,y,.0])+M[:,3]; discs.append(((q-cp)/S,.10*ch.h[ch.N]/S,-R[:,0],1.,np.array([1.,.56,.15])*(.55*a*g*P.ux[8])))
        dyn=[]
        for cb in s.extra:
            o=cb(t,cam)
            if o is None: continue
            if isinstance(o,list):
                for (k,g,M,uid,mask) in o: push(k,g,M,uid,mask)
            else: dyn.append(o)
        a=rt.insts(len(L)); a['xf']=np.array([l[0] for l in L]); a['kind']=[l[1] for l in L]; a['id']=[l[2] for l in L]; a['uid']=[l[3] for l in L]; a['mask']=[l[4] for l in L]
        for (Mx,kind,ids,uid,mask) in dyn:   # vectorised actors: n x 3 x 4 metres
            b=rt.insts(len(Mx)); X=Mx/S; X[:,:,3]=(Mx[:,:,3]-cp)/S; b['xf']=X; b['kind']=kind; b['id']=ids; b['uid']=uid; b['mask']=mask; a=np.concatenate([a,b])
        rt.top(a); s.puffs(t,cam)
        rt.put(film.dom,s.dp); discs=discs[-4000:]; P.ndiscs=len(discs)
        if discs:
            d=np.zeros(len(discs),rt.DISC); d['p']=[q[0] for q in discs]; d['r']=[q[1] for q in discs]; d['n']=[q[2] for q in discs]; d['e']=[q[4] for q in discs]; rt.put(film.discs,d)
        # analytic occluders: wall + last 4 dominoes
        P.nbox=0
        for k in (ch.N,ch.N-1,ch.N-2,ch.N-3,ch.N-4):
            M=s.domM(k,th[k]); b=P.box[P.nbox]; R=M[:,:3]/ch.h[k]; c=M[:,:3]@np.array([-ch.TH/2,.5,0])+M[:,3]; rt.v3(b.c,c); rt.v3(b.ax,R[:,0]); rt.v3(b.ay,R[:,1]); rt.v3(b.az,R[:,2]); b.hx=ch.h[k]*ch.TH/2; b.hy=ch.h[k]/2; b.hz=ch.h[k]*ch.W/2; P.nbox+=1
    def puffs(s,t,cam):
        P=s.P; S=cam['S']; cp=cam['pos']; P.npuff=0
        for (c,R,H,d,age,seed,tint,ring) in (s.pufff(t,cam) if hasattr(s,'pufff') else [])[:16]:
            q=P.puff[P.npuff]; rt.v3(q.c,(np.asarray(c)-cp)/S); q.R=R/S; q.H=H/S; q.dens=d; q.age=age; q.seed=seed; rt.v3(q.tint,tint); q.ring=ring; P.npuff+=1
def camdays(t):
    import cam; return cam.day(t)
def spark(t):
    'where the second push is: position (m), radius (m), strength'
    x=t-ch.T_WALLHIT-ch.PUL0; S=ch.H0*np.exp(ch.LNS*38)
    if x<-.35 or x>ch.PULD+.25: return None
    i=float(ch.ipulse(t)); h=ch.H0*np.exp(ch.LNS*i); p=ch.pos(i); y=te.hz([p.real],[p.imag])[0] if h<3000 else -abs(p)**2/(2*te.PLR); g=float(np.interp(x,[-.35,0,.12,1.6,ch.PULD-.1,ch.PULD+.25],[0,.35,1.,1.7,1.3,0])); return np.array([p.real,float(y)+max(.55*h,.006*S),p.imag]),float(max(.0042*S*g**.5,.030*h)),g
def climb(t):
    'how far up the slab the light has split it, 0 foot .. past 1.5 everywhere'
    x=t-ch.T_WALLGO+.12; return float(1.75*np.clip(x/3.4,0,1)**.85) if x>0 else 0.
def crackglow(t): x=t-ch.T_WALLGO; return float(np.interp(x,[-.12,0,.5,2.3,2.75,4.2,9.,11.6,13.6],[0,1.6,1.1,1.15,1.7,.62,.40,.30,0.]))
def pulse(i,t):
    'after the slab refuses, the push itself runs the whole chain again as light'
    x=t-ch.T_WALLHIT; base=1-.70*np.clip(x/2.0,0,1) if x>0 else 1.; tp=float(ch.tpulse(i))-ch.T_WALLHIT; g=5.5*np.exp(-((x-tp)/.20)**2 if x<tp else -(x-tp)/.9); return (base+g+ .70*float(np.clip((x-tp)/.3,0,1))*(x>0)) if x>0 else 1.
def pips(n):
    k=.135; o=[]
    if n&1: o.append((0,0))
    if n>=2: o+=[(-k,k),(k,-k)]
    if n>=4: o+=[(k,k),(-k,-k)]
    if n>=6: o+=[(-k,0),(k,0)]
    return o
def noise_tex(n=128,seed=4):
    """tileable perlin+worley mix, 0..1"""
    import torch; d='cuda'; g=torch.arange(n,device=d)/n; X,Y,Z=torch.meshgrid(g,g,g,indexing='ij'); rs=torch.Generator(device=d); rs.manual_seed(seed); out=0; amp=1.
    def per(f):
        G=torch.randn(f,f,f,3,generator=rs,device=d); G=G/G.norm(dim=-1,keepdim=True); x,y,z=X*f,Y*f,Z*f; i,j,k=[v.floor().long() for v in (x,y,z)]; u,v,w=x-i,y-j,z-k; q=lambda t:t*t*t*(t*(t*6-15)+10); s=0
        for a in (0,1):
            for b in (0,1):
                for c in (0,1): gg=G[(i+a)%f,(j+b)%f,(k+c)%f]; s=s+((u-a)*gg[...,0]+(v-b)*gg[...,1]+(w-c)*gg[...,2])*(q(u) if a else 1-q(u))*(q(v) if b else 1-q(v))*(q(w) if c else 1-q(w))
        return s
    def wor(f):
        Pn=torch.rand(f,f,f,3,generator=rs,device=d); x,y,z=X*f,Y*f,Z*f; i,j,k=[v.floor().long() for v in (x,y,z)]; m=torch.full_like(x,9.)
        for a in (-1,0,1):
            for b in (-1,0,1):
                for c in (-1,0,1): p=Pn[(i+a)%f,(j+b)%f,(k+c)%f]; m=torch.minimum(m,(i+a+p[...,0]-x)**2+(j+b+p[...,1]-y)**2+(k+c+p[...,2]-z)**2)
        return 1-m.sqrt().clamp(max=1)
    v=per(4)*.9+per(8)*.5+per(16)*.28+per(32)*.15; v=(v-v.mean())/v.std()*.17+.5; w=wor(6)*.6+wor(12)*.27+wor(24)*.13; w=(w-w.mean())/w.std()*.17+.5; o=(v*.55+w*.45); o=(o-o.mean())/o.std()*.18+.5
    o=o.clamp(0,1).permute(2,1,0).contiguous().cpu().numpy().astype(np.float32); return rt.L.rt_tex3(o.ctypes.data,n,n,n,1)
