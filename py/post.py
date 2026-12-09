import torch, torch.nn.functional as F, numpy as np, math
dev='cuda'
def gauss(x,s):
    r=int(math.ceil(s*3)); k=torch.exp(-.5*(torch.arange(-r,r+1,device=dev).float()/s)**2); k/=k.sum(); c=x.shape[1]; x=F.conv2d(F.pad(x,(r,r,0,0),mode='replicate'),k.view(1,1,1,-1).repeat(c,1,1,1),groups=c); return F.conv2d(F.pad(x,(0,0,r,r),mode='replicate'),k.view(1,1,-1,1).repeat(c,1,1,1),groups=c)
def bloom(x,k=7):
    """energy-spreading pyramid: tight halo to frame-wide veil"""
    H,W=x.shape[2:]; out=0; y=x; w=[.30,.24,.18,.12,.08,.05,.03][:k]; lv=[]
    for i in range(k): y=F.avg_pool2d(gauss(y,1.2),2,ceil_mode=True); lv.append(gauss(y,1.6))
    acc=lv[-1]*w[-1]
    for i in range(k-2,-1,-1): acc=F.interpolate(acc,size=lv[i].shape[2:],mode='bilinear',align_corners=False)+lv[i]*w[i]
    return F.interpolate(acc,size=(H,W),mode='bilinear',align_corners=False)/sum(w)
A=torch.tensor([[.59719,.35458,.04823],[.07600,.90834,.01566],[.02840,.13383,.83777]],device=dev); B=torch.tensor([[1.60475,-.53108,-.07367],[-.10208,1.10813,-.00605],[-.00327,-.07276,1.07602]],device=dev)
def aces(x): v=torch.einsum('ij,bjhw->bihw',A,x); v=(v*(v+.0245786)-.000090537)/(v*(.983729*v+.4329510)+.238081); return torch.einsum('ij,bjhw->bihw',B,v).clamp(0,1)
_g={}
def box(x,r): k=2*r+1; return F.avg_pool2d(F.pad(x,(r,r,r,r),mode='replicate'),k,1)
def open_shadows(x,k,piv=.16,lo=.0035,mx=2.3):
    'lift the murk, keep the black: an edge-aware local exposure (guided filter on log light). k 0..1'
    H,W=x.shape[2:]; l=(x*torch.tensor([.2126,.7152,.0722],device=dev).view(1,3,1,1)).sum(1,keepdim=True); L=torch.log2(l.clamp(min=1e-5)); s=F.avg_pool2d(L,4,ceil_mode=True); r=22; m=box(s,r); v=box(s*s,r)-m*m; a=v/(v+.55); b=m-a*m; a,b=box(a,r),box(b,r)
    a=F.interpolate(a,size=(H,W),mode='bilinear',align_corners=False); b=F.interpolate(b,size=(H,W),mode='bilinear',align_corners=False); Lb=a*gauss(L,1.5)+b; base=torch.exp2(Lb); g=(piv/base.clamp(min=1e-5)).clamp(min=1)**(.62*k); g=g.clamp(max=mx); w=((torch.log2(base)-math.log2(lo))/1.8).clamp(0,1); w=w*w*(3-2*w); return x*(1+(g-1)*w)
def finish(hdr,exp,t,day=0.,sun=None,frame=0,grain=1.,veil=0.,lift=0.,burst=0.,gold=0.,sat=1.,con=1.,warm=0.):
    """hdr: HxWx3 numpy/torch scene-linear -> uint8 HxWx3"""
    x=torch.as_tensor(hdr,device=dev).float().permute(2,0,1)[None]*exp; H,W=x.shape[2:]
    if lift>0: x=open_shadows(x,lift)
    hot=x.clamp(max=60.); b=bloom(hot); x=x*(1-.085)+b*.085; hi=(hot-1.2).clamp(min=0); x=x+bloom(hi)*(.10+.05*(1-day))
    if sun is not None: # star and veil from the real sun disc only
        sx,sy,vis=sun
        if vis>0:
            yy,xx=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(W,device=dev).float(),indexing='ij'); dx=(xx-sx)/W; dy=(yy-sy)/W; r=torch.sqrt(dx*dx+dy*dy)+1e-5; a=torch.atan2(dy,dx); ray=(.55+.45*torch.cos(a*6+.35)).clamp(min=0)**14+.45*(.5+.5*torch.cos(a*14+1.1)).clamp(min=0)**18+.25*(.5+.5*torch.cos(a*31+2)).clamp(min=0)**6; C3=lambda *v:torch.tensor(v,device=dev).view(3,1,1); core=.030/(r*r*900+.35)*9; g=vis*((core+ray*.14*torch.exp(-r*11))[None]*C3(1.,.76,.44)+(.13*torch.exp(-r*8))[None]*C3(1.,.60,.24)+(.060*torch.exp(-r*2.7))[None]*C3(1.,.42,.13)); x=x+g[None]*1.6
            if gold>0 or burst>0: # the sun lets go: light fills the air instead of staining it, strongest in the first second
                air=torch.exp(-r*2.1)[None]*C3(1.,.42,.07)*(.17*gold)+torch.exp(-r*5.5)[None]*C3(1.,.66,.24)*(.50*gold)+torch.exp(-r*1.5)[None]*C3(1.,.52,.13)*(.46*burst)+(ray*torch.exp(-r*2.3))[None]*C3(1.,.70,.28)*(.95*burst+.20*gold); x=x*(1+.12*gold)+air[None]*min(1.,vis*1.6)
    if con!=1.:   # cut through haze: a power curve on light about mid grey, colour kept
        l=(x*torch.tensor([.2126,.7152,.0722],device=dev).view(1,3,1,1)).sum(1,keepdim=True).clamp(min=1e-5); g=(l/.22)**(con-1); g=torch.where(l>.22,1+(g-1)*.55,g); x=x*g
    if warm>0: x=x*(1+warm*torch.tensor([.10,-.01,-.16],device=dev).view(1,3,1,1))
    # grade: cool the blacks a little at night, warm the day
    l=(x*torch.tensor([.2126,.7152,.0722],device=dev).view(1,3,1,1)).sum(1,keepdim=True)
    ns=torch.tensor([.90,1.0,1.16],device=dev).view(1,3,1,1); ds=torch.tensor([1.05,1.,.94],device=dev).view(1,3,1,1); sh=torch.exp(-l*5.); x=x*(1+(ns-1)*sh*(1-day)+(ds-1)*day*.7); x=l+(x-l)*((1.10+.05*(1-day))*sat); x=x.clamp(min=0)
    key=('v',H,W)
    if key not in _g: yy,xx=torch.meshgrid(torch.linspace(-1,1,H,device=dev)*H/W,torch.linspace(-1,1,W,device=dev),indexing='ij'); _g[key]=(1-.30*((xx*xx+yy*yy)/1.32)**1.5)[None,None]
    x=x*_g[key]; y=aces(x*1.02); y=torch.where(y<=.0031308,12.92*y,1.055*y.clamp(min=1e-8)**(1/2.4)-.055)
    gen=torch.Generator(device=dev); gen.manual_seed(1000+frame); n=torch.randn(1,1,H,W,generator=gen,device=dev); n=gauss(n,.62)*1.9; y=y+n*(.0085*grain)*(1-.55*y.mean(1,keepdim=True)); y=y+(torch.rand(1,3,H,W,generator=gen,device=dev)-.5)/255
    return (y.clamp(0,1)[0].permute(1,2,0)*255+.5).to(torch.uint8).cpu().numpy()
def sunpos(c,w,h,SUN,trace=None):
    z=SUN@c['z']
    if z<=0: return None
    fx=math.tan(math.radians(c['fov']/2)); fy=fx*h/w; return ((SUN@c['x'])/z/fx*.5+.5)*w,(.5-(SUN@c['y'])/z/fy*.5)*h
