# training pairs for the film's own denoiser: windows of real 1080p frames, few samples vs many, independent seeds
import sys,os,time,numpy as np, world,shot,cam,rt,clock
O='/content/megascale-world/cache/dn/'; os.makedirs(O,exist_ok=True); N=int(sys.argv[1]); W=world.build(1.); shot.defaults(W.P); F=rt.Film(1920,1080); r=np.random.RandomState(7 if len(sys.argv)<3 else 99); w,h=640,360
def grab(x,y):
    o=[]
    for k in range(4): a=F.get(k)[y:y+h,x:x+w]; o.append(a)
    n=o[0][...,3:4]; c=o[0][...,:3]/n; al=o[1][...,:3]/n; nr=o[2][...,:3]/n; z=o[2][...,3:]/n; m1=o[3][...,1:2]/n; m2=o[3][...,:1]/n; return np.concatenate([c,al,nr,z,np.maximum(m2-m1*m1,0)/n],-1).astype(np.float32)
t0=time.time(); perm=r.permutation(N)
for i in range(N):
    q=r.rand(6); fn=O+'%s%04d.npz'%(sys.argv[2] if len(sys.argv)>2 else '',perm[i])
    if os.path.exists(fn): continue
    ft=(perm[i]+q[0])/N*clock.LEN; t=clock.scene(ft); sh=clock.rate(ft)/60.; shot.grade(W.P,t); n=shot.subs(t,sh); x,y=int(q[1]*(1920-w)),int(q[2]*(1080-h)); win=(x,y,w,h); E=cam.at(t)['exp']
    sp=int([64,96,128,192][int(q[3]*4)]); shot.render(W,F,t,cam.at,sp,n,sh,win=win,seed=100000+i); a=grab(x,y); shot.render(W,F,t,cam.at,1536,max(n,12),sh,win=win,seed=900000+i); b=grab(x,y); np.savez(fn,a=a.astype(np.float32),b=b[...,:3],E=E,t=t,day=cam.day(t))
    if i%10==0: print(i,round(t,1),sp,n,round(time.time()-t0),flush=True)
