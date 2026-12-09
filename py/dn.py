# the film's own denoiser: a small U-Net trained only on this film's renders
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, glob, sys, time
dev='cuda'; CK='/content/megascale-world/cache/dn.pt'
def cb(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1,padding_mode='replicate'),nn.LeakyReLU(.1,True),nn.Conv2d(o,o,3,padding=1,padding_mode='replicate'),nn.LeakyReLU(.1,True))
class Net(nn.Module):
    def __init__(s,c=(40,56,80,112,160)):
        super().__init__(); s.inp=cb(11,c[0]); s.d=nn.ModuleList([cb(c[i],c[i+1]) for i in range(4)]); s.u=nn.ModuleList([cb(c[i+1]+c[i],c[i]) for i in range(4)]); s.out=nn.Conv2d(c[0]+11,32,3,padding=1,padding_mode='replicate'); s.o2=nn.Conv2d(32,3,3,padding=1,padding_mode='replicate'); nn.init.zeros_(s.o2.weight); nn.init.zeros_(s.o2.bias)
    def forward(s,x):
        H,W=x.shape[2:]; ph,pw=(-H)%16,(-W)%16; x0=F.pad(x,(0,pw,0,ph),mode='replicate'); k=[s.inp(x0)]
        for d in s.d: k.append(d(F.max_pool2d(k[-1],2)))
        y=k.pop()
        for i in (3,2,1,0): y=s.u[i](torch.cat([F.interpolate(y,scale_factor=2,mode='nearest'),k.pop()],1))
        y=s.o2(F.leaky_relu(s.out(torch.cat([y,x0],1)),.1)); return (x0[:,:3]+y)[:,:,:H,:W]
def enc(c): return torch.log1p(c.clamp(min=0)*8)/2
def dec(y): return torch.expm1(y.clamp(min=0)*2)/8
def feats(a,E):
    'a: B,11,H,W colour albedo normal depth var ; E exposure'
    return torch.cat([enc(a[:,:3]*E),a[:,3:6].clamp(0,2),a[:,6:9],1/(1+a[:,9:10].clamp(min=0)),(a[:,10:11].clamp(min=0).sqrt()*8).clamp(max=3)],1)
_n=None
def apply(F_,E):
    """F_: Film with a finished frame. returns denoised HDR (H,W,3) numpy scene-linear"""
    global _n
    if _n is None: _n=Net().to(dev); _n.load_state_dict(torch.load(CK)); _n.eval()
    b=[torch.from_numpy(F_.get(k)).to(dev) for k in range(4)]; n=b[0][...,3:4]; m1=b[3][...,1:2]/n; m2=b[3][...,:1]/n; a=torch.cat([b[0][...,:3]/n,b[1][...,:3]/n,b[2][...,:3]/n,b[2][...,3:]/n,(m2-m1*m1).clamp(min=0)/n],-1).permute(2,0,1)[None]
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16): y=_n(feats(a,E))
    y=dec(y.float())/E; c=a[:,:3]; hot=((c*E).amax(1,keepdim=True)-12).clamp(0,12)/12; return (y*(1-hot)+c*hot)[0].permute(1,2,0)
def disp(y): x=dec(y); x=x*(2.51*x+.03)/(x*(2.43*x+.59)+.14); return x.clamp(1e-5,1)**.4545
if __name__=='__main__':
    fs=sorted(glob.glob('/content/megascale-world/cache/dn/*.npz')); print(len(fs)); X=[];Y=[]
    for f in fs:
        z=np.load(f); a=torch.from_numpy(z['a']).permute(2,0,1)[None].to(dev); E=float(z['E']); X.append(feats(a,E).half()); Y.append(enc(torch.from_numpy(z['b']).permute(2,0,1)[None].to(dev)*E).half())
    X=torch.cat(X);Y=torch.cat(Y); val=torch.arange(5,len(X),14); tr=torch.tensor([i for i in range(len(X)) if i not in set(val.tolist())]); net=Net().to(dev); N=int(sys.argv[1]) if len(sys.argv)>1 else 40000; opt=torch.optim.Adam(net.parameters(),2.5e-4,betas=(.9,.99)); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-4,N,pct_start=.05); t0=time.time(); C=256; B=12
    def met(a,b): return (F.l1_loss(disp(a),disp(b))).item()
    for it in range(N):
        i=tr[torch.randint(len(tr),(B,))]; xs=[];ys=[]
        for j in i.tolist(): y0=np.random.randint(0,360-C+1); x0=np.random.randint(0,640-C+1); xs.append(X[j,:,y0:y0+C,x0:x0+C]); ys.append(Y[j,:,y0:y0+C,x0:x0+C])
        x=torch.stack(xs).float(); y=torch.stack(ys).float()
        if np.random.rand()<.5: x,y=x.flip(3),y.flip(3)
        if np.random.rand()<.25: x,y=x.transpose(2,3),y.transpose(2,3)
        with torch.autocast('cuda',torch.bfloat16): o=net(x)
        o=o.float(); d=disp(o)-disp(y); l=torch.sqrt((o-y)**2+1e-5).mean()+1.5*torch.sqrt(d**2+1e-6).mean()+.7*((d[...,1:]-d[...,:-1]).abs().mean()+(d[...,1:,:]-d[...,:-1,:]).abs().mean()); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
        if it%2000==0 or it==N-1:
            net.eval(); a=b=0
            with torch.no_grad():
                for j in val.tolist():
                    with torch.autocast('cuda',torch.bfloat16): q=net(X[j:j+1].float())
                    a+=met(q.float(),Y[j:j+1].float()); b+=met(X[j:j+1,:3].float(),Y[j:j+1].float())
            net.train(); print(it,'loss %.4f'%l.item(),'val %.5f noisy %.5f'%(a/len(val),b/len(val)),round(time.time()-t0),flush=True); torch.save(net.state_dict(),CK)
