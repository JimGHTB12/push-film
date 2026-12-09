# clipping meter: every vertex of every ladybug part against domino 0, per film frame (shutter open / mid / close). depth in mm. usage: clip.py first last [step]
import sys,numpy as np,rt,clock
_V=[]; _m=rt.mesh
def cap(V,I,N=None,C=None,*a,**k): _V.append(np.asarray(V,float).reshape(-1,3)); return len(_V)-1
def setup():
    global g,nm,world,bug,ch
    import world,bug,chain as ch; rt.mesh=cap; _V.clear(); g=bug.build(); rt.mesh=_m; nm={v:k for k,v in g.items()}
def dom(t):
    th=ch.angles(t)[0]; a=ch.yaw[0]; f=np.array([np.cos(a),0,np.sin(a)]); up=np.array([0,1.,0]); r=np.cross(f,up); c,s=np.cos(th),np.sin(th); X=f*c-up*s; Y=f*s+up*c; p=ch.p[0]; return np.stack([X,Y,np.cross(X,Y)]),np.array([p.real,0,p.imag]),ch.h[0],th
def depth(t,M=None,k=None):
    'worst signed depth inside domino 0 (h units, >0 = inside) per part'
    if M is None: M,k,_=world.bugstate(t)
    R,p,h,th=dom(t); o={}
    for n,(kind,id_,A,uid,mask) in enumerate(bug.pose(g,M,**k)):
        P=_V[id_]@A[:,:3].T+A[:,3]; q=(P-p)@R.T/h; d=np.minimum.reduce([q[:,0]+ch.TH,-q[:,0],q[:,1],1-q[:,1],ch.W/2-np.abs(q[:,2])]); j=nm[id_]; o[j]=max(o.get(j,-9),float(d.max()))
    return o
if __name__=='__main__':
    setup(); a,b=int(sys.argv[1]),int(sys.argv[2]); st=int(sys.argv[3]) if len(sys.argv)>3 else 1; W=(-9,0,''); bad=[]
    for f in range(a,b+1,st):
        ft=(f+.5)/30; m={}
        for e in (-.72,0,.72):
            for k,v in depth(clock.scene(ft)+e*clock.rate(ft)/60.).items(): m[k]=max(m.get(k,-9),v)
        w=max(m.items(),key=lambda x:x[1])
        if w[1]>0: bad.append(f)
        if w[1]>W[0]: W=(w[1],f,w[0])
        if '-v' in sys.argv or (f-a)%(5*st)==0: print(f,'t%.2f th%.3f'%(clock.scene(ft),dom(clock.scene(ft))[3]),' '.join('%s %+.2f'%(k,v*12) for k,v in m.items() if v>-.06),'mm')
    print('worst %.2f mm (%s, frame %d)'%(W[0]*12,W[2],W[1]),'| frames clipping:',len(bad),(bad[0],bad[-1]) if bad else '')
