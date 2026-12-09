import sys; A=sys.argv[:]; sys.argv=['x','x']
import encode,numpy as np,os; from PIL import Image,ImageDraw
fs=[f for f in map(int,A[2].split(",")) if os.path.exists(encode.O+"%05d.npy"%f)]; c=int(A[3]); w=int(A[4]); im=[]
for f in fs: g=Image.fromarray(encode.grade(f)).resize((w,w*9//16),3); ImageDraw.Draw(g).text((4,2),'%d %.1fs'%(f,f/30),fill=(255,255,255)); im.append(np.asarray(g))
while len(im)%c: im.append(im[0]*0)
Image.fromarray(np.concatenate([np.concatenate(im[i:i+c],1) for i in range(0,len(im),c)])).save(A[1],quality=92)
