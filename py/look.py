import sys,time,numpy as np; import world,shot,cam,rt,chain as ch
from PIL import Image,ImageDraw
def go(W,times,out,w=960,h=540,spp=64,cols=2,sub=1,lens=True,F=None):
    F=F or rt.Film(w,h); ims=[]
    for t in times:
        c=cam.at(t); shot.grade(W.P,t) if hasattr(shot,'grade') else None; t0=time.time(); im=shot.render(W,F,t,cam.at if sub>1 else c,spp,sub); dt=time.time()-t0; g=Image.fromarray(shot.final(W,F,t,im)); ImageDraw.Draw(g).text((4,3),f"{t:.1f} u{cam.ucam(t):.1f} {dt:.1f}s",fill=(255,255,0)); ims.append(np.asarray(g))
    while len(ims)%cols: ims.append(np.zeros_like(ims[0]))
    Image.fromarray(np.concatenate([np.concatenate(ims[i:i+cols],1) for i in range(0,len(ims),cols)])).save(out,quality=92)
if __name__=='__main__':
    W=world.build(.6); shot.defaults(W.P); T=[float(x) for x in sys.argv[2].split(',')]; n=int(sys.argv[3]) if len(sys.argv)>3 else 8
    for k in range(0,len(T),n): go(W,T[k:k+n],f'/content/megascale-world/out/{sys.argv[1]}_{k//n}.jpg')
