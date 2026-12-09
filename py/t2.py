import sys,time,numpy as np; import scene,shot,cam,rt,chain as ch,assets as A,bug,populate as PO
from PIL import Image
W=scene.World(.5,range(-9,47)); t0=time.time()
ms=[A.moss(i) for i in range(8)]; sp=[A.spore(i) for i in range(4)]; pb=[A.pebble(i) for i in range(6)]+[A.pebble(9,(.30,.24,.18)),A.pebble(10,(.10,.10,.12))]; sh=[A.shroom(i,i%4) for i in range(6)]; dw=[A.dew()]; gr=[A.grass(i) for i in range(6)]; cl=[A.clover(i) for i in range(4)]; fe=[A.fern(i) for i in range(3)]
bg=bug.build(); print('assets',time.time()-t0)
S=lambda *a,**k: print(k.get('name'),PO.scatter(W,*a,**k))
S(ms,-4,7,.0022,(.004,.0085),1,phmin=.17,clump=(.02,.75,1.),name='moss',relmax=.62)
S(ms,-2,6,.0035,(.0015,.003),2,name='mosslow',relmax=.2)
S(sp,-1,6,.009,(.010,.020),3,phmin=.2,name='spore')
S(pb,-5,9,.0035,(.0004,.0018),4,name='grit',sink=.2,tilt=.5,sight=False); S(pb,1,12,.03,(.003,.015),5,phmin=.2,name='pebble',sink=.25,tilt=.4)
S(sh,.5,9,.022,(.012,.045),6,phmin=.24,name='shroom',clump=(.05,.5,1.),tilt=.12); S(cl,3,10,.05,(.03,.07),7,phmin=.26,clump=(.2,.5,1.),name='clover')
S(gr,4.5,14,.035,(.06,.22),8,phmin=.24,name='grass',clump=(.5,.6,1.)); S(fe,7.5,15,.5,(.3,.7),9,phmin=.3,name='fern')
S(sh,8,16,.6,(.2,.9),10,phmin=.3,name='bigshroom',clump=(2.,.6,1.)); S(dw,-4,3,.004,(.0002,.0007),11,name='dew',sink=0,tilt=0,sight=False)
W.extra.append(lambda t,c: bug.pose(bg,buglook(t),ph=t*.0,ant=t,look=(.2,.1)))
def buglook(t):
    a=ch.hdg(0); p=ch.p[0]; f=np.array([np.cos(a),0,np.sin(a)]); L=.0072; pos=np.array([p.real,0,p.imag])-f*(.0012*1.6+.0046); M=np.eye(4); M[:3,0]=f*L; M[:3,1]=[0,L,0]; M[:3,2]=np.cross(f,[0,1,0])*L; M[:3,3]=pos+[0,float(PO.te.hz([pos[0]],[pos[2]])[0]),0]; return M
W.finish(); shot.defaults(W.P); F=rt.Film(1280,720)
h,p,f,r=cam.frame(0)
def c1(off,tgt,fov,fs,ff): c=cam.simcam(0,off,tgt,fov); c['lens']=fs; c['focus']=ff or c['focus']; c['exp']=15; return c
for k,(t,c) in enumerate([(7.,c1((-.7,1.6,.45),(-.25,0,.30),50,.03,None)),(7.,c1((-1.3,.55,.35),(1.5,-.9,.9),60,.02,1.0)),(13.,cam.at(13.)),(17.,cam.at(17.))]):
    c.setdefault('exp',14); t0=time.time(); im=shot.render(W,F,t,c,128); print(time.time()-t0); shot.save(im,f'/content/megascale-world/out/t2_{k}.jpg',c['exp'])
