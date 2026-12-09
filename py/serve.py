# persistent look server: keeps the world on the GPU, reloads code and device programs on every request
import sys,os,time,importlib,traceback,io,contextlib
D='/content/megascale-world/srv/'; open(D+'ready','w').write('0')
import numpy as np, rt, world, shot, cam, post, bug, build as B, assets as A, scene, chain as ch
W=world.build(float(sys.argv[1]) if len(sys.argv)>1 else .6)
pb=[A.pebble(i) for i in range(6)]+[A.pebble(9,(.30,.24,.18)),A.pebble(10,(.10,.10,.12))]; FS={}
def film(w,h):
    if (w,h) not in FS: FS[(w,h)]=rt.Film(w,h)
    F=FS[(w,h)]; P=rt.P; P.accum,P.albedo,P.normal,P.aux=F.buf; P.width,P.height=w,h; P.env=F.env; P.discs=F.discs; P.dom=F.dom; return F
ir0=os.path.getmtime(rt.ROOT+'/dev.optixir'); open(D+'ready','w').write('1')
while True:
    fs=sorted(f for f in os.listdir(D) if f.endswith('.req'))
    if not fs: time.sleep(.1); continue
    n=D+fs[0][:-4]; os.rename(n+'.req',n+'.done'); src=open(n+'.done').read(); o=io.StringIO()
    with contextlib.redirect_stdout(o),contextlib.redirect_stderr(o):
        try:
            m=os.path.getmtime(rt.ROOT+'/dev.optixir')
            if m!=ir0: rt.L.rt_pipeline((rt.ROOT+'/dev.optixir').encode()); ir0=m
            for x in (bug,B,cam,world,post,shot): importlib.reload(x)
            W.extra=[]; world.actors(W,pb,None); importlib.reload(scene); W.__class__=scene.World; shot.defaults(W.P); t0=time.time(); exec(src,dict(globals())); print('done',round(time.time()-t0,1),'s')
        except Exception: traceback.print_exc()
    open(n+'.tmp','w').write(o.getvalue()); os.rename(n+'.tmp',n+'.out')
