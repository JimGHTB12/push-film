import sys; sys.argv=['x','x']
import encode,cam,clock,post,numpy as np; from PIL import Image,ImageDraw
r=[]
def G(f,**k):
    h=np.load(encode.O+'%05d.npy'%f).astype(np.float32); t=clock.scene((f+.5)/30); c=cam.at(t); e=k.pop('ex',1.); return post.finish(h,c['exp']*encode.lift(f/30)*e,t,cam.day(t),encode.sunvis(c,h),f,**k)
for f,k in ((330,dict(lift=1.)),(420,dict(lift=1.)),(800,dict(lift=1.)),(880,dict(lift=1.)),(1380,dict(lift=1.)),(1470,dict(lift=1.)),(2000,dict(lift=.8)),(2320,dict(lift=.8)),(2684,dict(gold=.6,burst=.8)),(2720,dict(gold=1.)),(2870,dict(lift=1.,ex=1.3)),(2940,dict(lift=1.,ex=1.25)),(3090,dict(lift=1.,ex=1.3)),(3200,dict(lift=.8,ex=1.15))):
    a,b=G(f),G(f,**k); p=np.concatenate([np.asarray(Image.fromarray(q).resize((720,405),3)) for q in (a,b)],1); p=Image.fromarray(p); ImageDraw.Draw(p).text((4,2),'%d'%f,fill=(255,255,255)); r.append(np.asarray(p))
for k in (0,1): Image.fromarray(np.concatenate(r[k*7:k*7+7])).save('../out/g%d.jpg'%k,quality=92)
