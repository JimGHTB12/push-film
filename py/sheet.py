# contact sheets from the stored master. usage: sheet.py OUT first last step cols tilewidth
import sys; A=sys.argv[:]; sys.argv=['x','x']
import encode,numpy as np,os; from PIL import Image,ImageDraw
o,a,b,s,c,w=A[1],*[int(x) for x in A[2:7]]; h=w*9//16; fs=[f for f in range(a,b,s) if os.path.exists(encode.O+'%05d.npy'%f)]; im=[]
for f in fs: g=Image.fromarray(encode.grade(f)).resize((w,h),3); ImageDraw.Draw(g).text((4,2),'%d %.1fs'%(f,f/30),fill=(255,255,255)); im.append(np.asarray(g))
while len(im)%c: im.append(np.zeros_like(im[0]))
Image.fromarray(np.concatenate([np.concatenate(im[i:i+c],1) for i in range(0,len(im),c)])).save(o,quality=92)
