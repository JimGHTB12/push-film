import numpy as np, torch
import chain as ch
dev='cuda'
PLR=2.4e6
_perm=torch.tensor(np.random.RandomState(5).permutation(4096),device=dev)
def _h(x,y,z): return _perm[(x+_perm[(y+_perm[z&4095])&4095])&4095]
def gn(x,y,z):
    xi,yi,zi=[torch.floor(v) for v in (x,y,z)]; fx,fy,fz=x-xi,y-yi,z-zi; xi,yi,zi=xi.long(),yi.long(),zi.long()
    f=lambda t:t*t*t*(t*(t*6-15)+10); u,v,w=f(fx),f(fy),f(fz)
    def g(a,b,c):
        h=_h(xi+a,yi+b,zi+c)&15; dx,dy,dz=fx-a,fy-b,fz-c; p=torch.where(h<8,dx,dy); q=torch.where(h<4,dy,torch.where((h==12)|(h==14),dx,dz)); return torch.where((h&1)==0,p,-p)+torch.where((h&2)==0,q,-q)
    l=torch.lerp
    return l(l(l(g(0,0,0),g(1,0,0),u),l(g(0,1,0),g(1,1,0),u),v),l(l(g(0,0,1),g(1,0,1),u),l(g(0,1,1),g(1,1,1),u),v),w)
def fbm(x,y,z,o,ridge=False,gain=.5):
    s=0;a=.5;pr=1
    for k in range(o):
        n=gn(x,y,z)
        if ridge: n=1-2*n.abs().clamp(max=.5)*1.; n=n*n; s=s+a*n*pr; pr=n.clamp(0,1)
        else: s=s+a*n
        a*=gain; x=x*2.03+3.1; y=y*2.03+1.7; z=z*2.03+5.3
    return s
def ss(a,b,x): t=((x-a)/(b-a)).clamp(0,1); return t*t*(3-2*t)
def lin(u,xs,ys): # piecewise-linear profile on torch
    xs=torch.tensor(xs,device=u.device,dtype=u.dtype); ys=torch.tensor(ys,device=u.device,dtype=u.dtype); i=torch.clamp(torch.searchsorted(xs,u.contiguous())-1,0,len(xs)-2); t=((u-xs[i])/(xs[i+1]-xs[i])).clamp(0,1); t=t*t*(3-2*t); return ys[i]+(ys[i+1]-ys[i])*t
def uof(r): return torch.log(r/(ch.C*ch.H0))/ch.LNS
def height(r,ph,oct=12):
    """r metres, ph = azimuth relative to the corridor. returns height/r, and masks"""
    u=uof(r); rho=torch.log(r); az=ph+ch.KAP*u; X,Y=torch.cos(az),torch.sin(az); wrap=lambda k:(X*k,Y*k,rho*k)
    aw=(torch.remainder(ph+np.pi,2*np.pi)-np.pi).abs()
    ps=torch.remainder(ph+np.pi,2*np.pi)-np.pi
    wide=lin(u,[-12,22,26,33,60],[1.0,1.0,1.75,1.75,1.75])   # the camera side of the corridor is an open valley once the land rises
    side=torch.where(ps>0,ss(.16,.9,ps/wide)*ss(0,.3,ps),ss(.16,.75,-ps)); cor=side+.05*ss(.05,.3,aw)
    roll=fbm(*wrap(1.6),oct)                      # rolling
    det=fbm(*wrap(9.),max(oct-3,2))
    wx=.18*fbm(*wrap(2.6),4); rid=fbm(X*1.9+wx,Y*1.9-wx,rho*1.9+wx,oct,ridge=True,gain=.44)
    A=lin(u,[-12,0,4,8,12,18,24,27,29,31,33,34.5,36,60],[.04,.04,.055,.055,.035,.02,.02,.05,.10,.12,.08,.02,0,0])
    B=lin(u,[-12,24,27,29.0,30.5,32,33.2,34.4,60],[0,0,.03,.15,.27,.25,.12,.0,0])
    mt=B*(rid*1.45-.25); mt=mt/torch.sqrt(1+(mt.clamp(min=0)/.20)**2); H=cor*(A*(roll*1.5+.25*det+.12)+mt) + A*.10*det
    # coast and sea: land falls below 0 past u~34, islands
    sea=lin(u,[-12,32.6,34.6,37,60],[0,0,.030,.030,.012]); isl=lin(u,[-12,33.5,35.5,38,42,60],[0,0,.050,.045,.02,.014])
    n=fbm(X*3.4+11,Y*3.4,rho*3.4,oct); n2=fbm(X*9+3,Y*9,rho*9,oct,ridge=True); H=H-sea+isl*(ss(.05,.35,n)*(1+2.*n2)*(cor*.9+.1)*1.2)
    return H,u,aw,rid,det,roll
def col(c): return torch.tensor(c,device=dev,dtype=torch.float32)
def colour(H,u,r,aw,rid,det,roll,ny):
    hm=H*r; n=(det*1.3+roll*.8)
    soil=col([.050,.036,.026]); moss=col([.045,.075,.022]); grass=col([.050,.085,.026]); path=col([.24,.20,.155]); rock=col([.17,.16,.165]); snow=col([.72,.77,.86]); forest=col([.018,.040,.024]); field=col([.10,.105,.04]); pave=col([.13,.12,.115]); sand=col([.30,.25,.17])
    m=lambda a,b,t:a+(b-a)*t[...,None]
    c=m(soil.expand(*u.shape,3),moss,ss(-.25,.25,n+.1)*(1-ss(4,7,u)))
    c=m(c,grass,ss(5,8,u)*(1-ss(17,20,u))*ss(-.35,.2,n+.15)); c=m(c,pave,ss(17.5,20,u)*(1-ss(24,25.5,u)))
    c=m(c,field,ss(24,25.5,u)*(1-ss(27,28.5,u))*ss(-.2,.2,n)); c=m(c,forest,ss(25.5,28,u)*ss(-.3,.1,n+.12))
    far=ss(26,29,u); c=m(c,rock,far*ss(.86,.70,ny+.10*n)); sl=1500+700*n; c=m(c,snow,far*ss(-250.,350.,hm-sl)*ss(.52,.74,ny))
    c=m(c,path,ss(.055,.030,aw+.02*n)*ss(6,9,u)*(1-ss(27,31,u))*.8)
    c=m(c,sand,ss(.004,.0,H)*ss(32.5,34,u))
    return c
def band(i,naz=3072,nr=384,w0=.10):
    """log-polar patch for domino index i (u in i-.5..i+.5), coordinates divided by h_i"""
    hb=ch.H0*ch.RS**i
    u=torch.linspace(i-.5,i+.5,nr+1,device=dev,dtype=torch.float64); r=ch.C*ch.H0*torch.exp(ch.LNS*u)
    q=torch.linspace(-1,1,naz+1,device=dev,dtype=torch.float64); k=3.2; ph=np.pi*torch.sinh(k*q)/np.sinh(k)   # dense near corridor
    R,PH=torch.meshgrid(r,ph,indexing='ij'); H,U,aw,rid,det,roll=height(R,PH); H[:,-1]=H[:,0]
    az=PH+ch.KAP*U; wat=(H<0)&(U>30); Hs=torch.where(wat,torch.zeros_like(H),H); x=R*torch.cos(az); z=R*torch.sin(az); y=Hs*R-R*R/(2*PLR); y=torch.where(R>3e5, torch.sqrt((PLR*PLR-R*R).clamp(min=0))-PLR+Hs*R, y)
    V=torch.stack([x,y,z],-1)/hb
    du=torch.gradient(V,dim=0)[0]; dq=torch.gradient(V,dim=1)[0]; n=torch.cross(dq,du,dim=-1); n=n/n.norm(dim=-1,keepdim=True).clamp(min=1e-30); n=torch.where(n[...,1:2]<0,-n,n)
    c=colour(H.float(),U.float(),R.float(),aw.float(),rid.float(),det.float(),roll.float(),n[...,1].float())
    dep=((-H*R)/ (0.01*R)).clamp(0,1); lights=torch.zeros_like(H)
    town=fbm(torch.cos(az)*6+40,torch.sin(az)*6,torch.log(R)*6,6); lights=ss(.06,.30,town)*ss(26.5,29,U)*ss(.07,.0,H)*(~wat)*.8
    lights=torch.maximum(lights,ss(.0,.22,town+.15)*ss(33.5,34.5,U)*ss(.03,0,H)*(~wat)*.9)
    A=torch.where(wat,(1-dep)*.49,.502+lights*.498)
    cq=(c.clamp(0,1).sqrt()*255+.5).long(); aq=(A*255+.5).clamp(0,255).long(); C=(cq[...,0]|(cq[...,1]<<8)|(cq[...,2]<<16)|(aq<<24))
    a=torch.arange(nr,device=dev)[:,None]*(naz+1)+torch.arange(naz,device=dev)[None]; a=a.reshape(-1); b=a+1; c_=a+naz+1; d=c_+1; ix=torch.cat([torch.stack([a,b,c_],1),torch.stack([b,d,c_],1)])
    return V.reshape(-1,3).float().cpu().numpy(),ix.to(torch.int32).cpu().numpy().astype(np.uint32),n.reshape(-1,3).float().cpu().numpy(),C.reshape(-1).cpu().numpy().astype(np.uint32),hb
def hz(x,z):
    """ground height in metres at points (numpy, metres)"""
    x=torch.tensor(np.asarray(x),device=dev,dtype=torch.float64); z=torch.tensor(np.asarray(z),device=dev,dtype=torch.float64); r=torch.sqrt(x*x+z*z).clamp(min=1e-5); u=uof(r); ph=torch.atan2(z,x)-ch.KAP*u; H,U,*_=height(r,ph); H=torch.where((H<0)&(U>30),torch.zeros_like(H),H); return (H*r-r*r/(2*PLR)).cpu().numpy()
