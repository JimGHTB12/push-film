import numpy as np, rt, chain as ch, terrain as te, cam, time
import assets as A
from geo import *
RS=np.random.RandomState
# camera path samples for clearance
_T=np.concatenate([np.arange(0,cam.T_DIVE,.1),np.arange(cam.T_DIVE,cam.T_END,.02)]); CT=_T
import hashlib,os
_k=hashlib.md5(b''.join(open('/content/megascale-world/py/'+f,'rb').read() for f in ('cam.py','chain.py','terrain.py'))).hexdigest()[:10]; _f=f'/content/megascale-world/cache/cam_{_k}.npz'; os.makedirs(os.path.dirname(_f),exist_ok=True)
if os.path.exists(_f): _z=np.load(_f); CP,CS=_z['CP'],_z['CS']
else: _c=[cam.base(t) for t in _T]; CP=np.array([c['pos'] for c in _c]); CS=np.array([c['S'] for c in _c]); np.savez(_f,CP=CP,CS=CS)
def u_of(x,z): return np.log(np.hypot(x,z)/(ch.C*ch.H0))/ch.LNS
def phi_of(x,z): u=u_of(x,z); a=np.arctan2(z,x)-ch.KAP*u; return (a+np.pi)%(2*np.pi)-np.pi
def xz(u,ph): r=ch.C*ch.H0*np.exp(ch.LNS*u); a=ph+ch.KAP*u; return r*np.cos(a),r*np.sin(a)
def vnoise(x,z,f,seed=0):
    import torch; d=te.dev; s=seed*13.7; return te.fbm(torch.tensor(x*f+s,device=d,dtype=torch.float64),torch.tensor(z*f-s,device=d,dtype=torch.float64),torch.full((len(x),),s+.5,device=d,dtype=torch.float64),4).cpu().numpy()
def clear_cam(x,y,z,R,H,k=.10,wedge=None):
    """keep mask: false where an object would hit the camera or (wedge) stand tall between camera and chain"""
    keep=np.ones(len(x),bool); r=np.hypot(x,z)
    for j in range(0,len(CP)):
        S=CS[j]; d=np.sqrt((x-CP[j,0])**2+(z-CP[j,2])**2); near=(d<R+k*S+.02*S)&(y+H>CP[j,1]-k*S); keep&=~near
    return keep
def sightline(x,y,z,R,H,frac=1.0,tsel=None):
    """false where an object blocks the line from the camera to the active domino's middle"""
    bad=np.zeros(len(x),bool); step=6
    for j in range(0,len(CP),step):
        if tsel and not(tsel[0]<=CT[j]<=tsel[1]): continue
        S=CS[j]; u=cam.ucam(CT[j]); p=ch.pos(u+.5); tg=np.array([p.real,.45*S*1.2,p.imag]); d=tg-CP[j]; L2=d[0]**2+d[2]**2; q=((x-CP[j,0])*d[0]+(z-CP[j,2])*d[2])/L2; ins=(q>.03)&(q<.93); cx=CP[j,0]+d[0]*q; cz=CP[j,2]+d[2]*q; off=np.hypot(x-cx,z-cz); hy=CP[j,1]+(tg[1]-CP[j,1])*q; wid=(.15+.55*q)*S*frac; bad|=ins&(off<R+wid)&(y+H>hy-(.10+.30*q)*S)
    return ~bad
WA=np.arctan2(cam.SUN[2],cam.SUN[0])
def opening(x,y,z,R,H):
    "the first and last shots look past her to the slab / the sun: keep that slice of horizon low"
    o=CP[0]; dx,dz=x-o[0],z-o[2]; d=np.hypot(dx,dz); a=(np.arctan2(dz,dx)-WA+np.pi)%(2*np.pi)-np.pi; el=np.degrees(np.arctan2(y+H-o[1],d)); w=.36+R/np.maximum(d,1e-9); lim=np.where(np.abs(a)<.18,5.5,9.5); return ~((np.abs(a)<w)&(el>lim)&(d>.0))
_BP=None
def bugline(x,y,z,R,H):
    import world; bad=np.zeros(len(x),bool)
    if np.hypot(x,z).min()>.6: return ~bad
    global _BP
    if _BP is None: _BP=[(j,world.bugstate(CT[j])[2]) for j in range(0,len(CP),4) if not 11<CT[j]<cam.T_HOME-.3][::3]
    for j,b in _BP:
        d=b-CP[j]; L2=d[0]**2+d[2]**2; q=((x-CP[j,0])*d[0]+(z-CP[j,2])*d[2])/L2; off=np.hypot(x-CP[j,0]-d[0]*q,z-CP[j,2]-d[2]*q); hy=CP[j,1]+(d[1]+.1*CS[j])*q; bad|=(q>.02)&(q<1.25)&(off<R+.46*CS[j]*(.25+.75*np.clip(q,0,1)))&(y+H>hy-.30*CS[j]*q)
        near=np.hypot(x-b[0],z-b[2])<.36*CS[j]+R*.6; bad|=near&(H>.12*CS[j])
    return ~bad
CNT={}
def scatter(W,ast,u0,u1,spacing,size,seed,ph=(-np.pi,np.pi),phmin=0.,slope=9.,tilt=.15,sink=.0,clump=None,cf=None,relmax=1e9,sight=True,camk=.10,mask=None,lampk=1.,hmin=-1e9,hmax=1e9,up=False,name='',yaw=None,flat=1.,lampr=1.,maxn=600000):
    """place assets: u range, spacing & size in metres. ph = relative azimuth range"""
    tot=0
    for b in range(int(np.floor(u0+.5)),int(np.ceil(u1-.5))+1):
        rs=RS(seed*1000+b+100); a0,a1=max(u0,b-.5),min(u1,b+.5)
        if a1<=a0: continue
        r0,r1=[ch.C*ch.H0*np.exp(ch.LNS*a) for a in (a0,a1)]; area=(r1*r1-r0*r0)/2*(ph[1]-ph[0]); n=int(min(area/spacing**2,maxn)); 
        if n<1: n=1 if rs.rand()<area/spacing**2 else 0
        if n==0: continue
        r=np.sqrt(r0*r0+(r1*r1-r0*r0)*rs.rand(n)); u=np.log(r/(ch.C*ch.H0))/ch.LNS; p=ph[0]+(ph[1]-ph[0])*rs.rand(n); sz=size[0]*(size[1]/size[0])**rs.rand(n); x,z=xz(u,p); hb=ch.H0*ch.RS**u
        k=(np.abs(p)>phmin)
        if clump: k&=(vnoise(x,z,1/clump[0],seed)+clump[1]>rs.rand(n)*clump[2])
        kind=rs.randint(0,len(ast),n); Hh=np.array([a.H for a in ast])[kind]*sz; Rr=np.array([a.R for a in ast])[kind]*sz; k&=(Hh<relmax*hb); 
        if mask is not None: k&=mask(x,z,u,p,rs)
        x,z,u,p,sz,kind,Hh,Rr=[v[k] for v in (x,z,u,p,sz,kind,Hh,Rr)]
        if len(x)==0: continue
        y=te.hz(x,z); r=np.hypot(x,z); k=(y+r*r/(2*te.PLR)>hmin)&(y+r*r/(2*te.PLR)<hmax); e=np.maximum(sz*.4,r*2e-4); gx=(te.hz(x+e,z)-y)/e; gz=(te.hz(x,z+e)-y)/e; k&=np.hypot(gx,gz)<slope; k&=clear_cam(x,y,z,Rr,Hh,camk)
        if sight: k&=sightline(x,y,z,Rr,Hh)
        k&=opening(x,y,z,Rr,Hh)&bugline(x,y,z,Rr,Hh)
        x,y,z,u,p,sz,kind,gx,gz=[v[k] for v in (x,y,z,u,p,sz,kind,gx,gz)]; n=len(x)
        if n==0: continue
        yw=rs.rand(n)*6.283 if yaw is None else yaw(x,z,u,p,rs); nx,ny,nz=(-gx*(0 if up else 1)+rs.randn(n)*tilt),np.ones(n),(-gz*(0 if up else 1)+rs.randn(n)*tilt); l=np.sqrt(nx*nx+1+nz*nz); U=np.stack([nx/l,ny/l,nz/l],1); F=np.stack([np.cos(yw),0*yw,np.sin(yw)],1); F=F-U*(F*U).sum(1,keepdims=True); F/=np.linalg.norm(F,axis=1,keepdims=True); G=np.cross(F,U)
        hbb=ch.H0*ch.RS**b; Mx=np.stack([F*sz[:,None],U*(sz*flat)[:,None],G*sz[:,None],np.stack([x,y-sink*sz,z],1)],2); place(W,b,ast,kind,Mx,rs,lampk,lampr); tot+=n
    CNT[name or str(seed)]=tot; return tot
def place(W,b,ast,kind,Mx,rs,lampk=1.,lampr=1.):
    """Mx: n x 3 x 4 metres"""
    hbb=ch.H0*ch.RS**b; n=len(Mx); uid=rs.randint(1,1<<27,n)
    for q,a in enumerate(ast):
        s=kind==q; c=int(s.sum())
        if not c: continue
        for part in a.parts:
            g,mk=part[0],part[1]; I=rt.insts(c); I['xf']=Mx[s]/hbb; I['kind']=part[2] if len(part)>2 else 0; I['id']=g; I['uid']=uid[s]; I['mask']=mk; W.add(b,I)
        for (lp,lr,le) in a.lamps:
            m=Mx[s]; pp=m[:,:,:3]@np.array(lp)+m[:,:,3]; sc=np.linalg.norm(m[:,:,0],axis=1); L=np.zeros(c,rt.LAMP); L['p']=pp; L['r']=lr*sc*lampr; L['e']=np.array(le)*lampk/lampr**2; W.lampl.append(L)
