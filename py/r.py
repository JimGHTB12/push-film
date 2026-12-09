# client: python3 r.py look NAME t,t,t [tiles] | hi NAME t,t [spp] [sub] | py FILE
import sys,time,os
D='/content/megascale-world/srv/'; a=sys.argv[1:]; i='%d'%(time.time()*1000)
if a[0]=='look': s="import look; importlib.reload(look); T=%r; n=%d\nfor k in range(0,len(T),n): look.go(W,T[k:k+n],'/content/megascale-world/out/%s_%%d.jpg'%%(k//n),F=film(960,540))"%([float(x) for x in a[2].split(',')],int(a[3]) if len(a)>3 else 8,a[1])
elif a[0]=='hi': s="from PIL import Image\nF=film(1920,1080)\nfor a in %r.split(','):\n    t=float(a); shot.grade(W.P,t); t0=time.time(); im=shot.render(W,F,t,cam.at,%d,%d); print(t,round(time.time()-t0,2)); Image.fromarray(shot.final(W,F,t,im)).save('/content/megascale-world/out/%s_%%s.jpg'%%a,quality=93)"%(a[2],int(a[3]) if len(a)>3 else 128,int(a[4]) if len(a)>4 else 8,a[1])
else: s=open(a[1]).read()
while open(D+'ready').read()!='1': time.sleep(.5)
open(D+i+'.t','w').write(s); os.rename(D+i+'.t',D+i+'.req')
while not os.path.exists(D+i+'.out'): time.sleep(.1)
print(open(D+i+'.out').read())
