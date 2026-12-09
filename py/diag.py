import numpy as np, world, shot, cam, rt
W=world.build(.15); shot.defaults(W.P); F=rt.Film(480,270); P=W.P
def go(t,name,**kw):
    c=cam.at(t); shot.grade(P,t)
    for a,b in kw.items():
        if a.startswith('u'): P.ux[int(a[1:])]=b
        else: setattr(P,a,b)
    im=shot.render(W,F,t,c,32,1); print(t,name,'exp',round(c['exp'],2)); print(np.round(im[::18,40:60].mean(1),3).tolist())
for t in (75.2,84.):
    go(t,'base'); go(t,'u16=0',u16=0.); go(t,'cloud0',cloud=0.); go(t,'u19=0',u19=0.); go(t,'u18=0',u18=0.); go(t,'all0',u16=0.,cloud=0.,u10=0.,u13=0.); P.sunE=0.; go(t,'sunE0'); P.sunE=9.
