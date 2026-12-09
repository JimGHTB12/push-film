import sys,time; import scene,shot,cam,rt,numpy as np, chain as ch
W=scene.World(.5); W.finish(); shot.defaults(W.P); F=rt.Film(960,540)
ims=[]
for t in (12.6,18,27,40,52,66,76,84.):
    u=cam.uof(t); c=cam.simcam(u,(-1.6,-2.3,.75),(1.2,.2,.75),60); t0=time.time(); im=shot.render(W,F,t,c,32); dt=time.time()-t0; ims.append(shot.tonemap(im*14.)**(1/2.2)); print(t,round(u,2),round(dt,2),im.mean())
from PIL import Image
g=np.concatenate([np.concatenate(ims[i:i+2],1) for i in range(0,8,2)]); Image.fromarray((g*255).astype(np.uint8)).resize((1600,1800)).save('/content/megascale-world/out/t1.jpg',quality=88)
