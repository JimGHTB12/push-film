import sys,time,numpy as np; import world,shot,cam,rt
from PIL import Image
W=world.build(1.); shot.defaults(W.P); F=rt.Film(1920,1080)
for a in sys.argv[2].split(','):
    t=float(a); shot.grade(W.P,t); t0=time.time(); im=shot.render(W,F,t,cam.at,int(sys.argv[3]) if len(sys.argv)>3 else 128,8); print(t,round(time.time()-t0,2)); Image.fromarray(shot.final(W,F,t,im)).save(f'/content/megascale-world/out/{sys.argv[1]}_{a}.jpg',quality=93)
