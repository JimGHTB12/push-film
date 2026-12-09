import numpy as np
from rt import rgba
def vnorm(V,I):
    n=np.zeros_like(V); f=np.cross(V[I[:,1]]-V[I[:,0]],V[I[:,2]]-V[I[:,0]])
    for k in range(3): np.add.at(n,I[:,k],f)
    l=np.linalg.norm(n,axis=1,keepdims=True); return n/np.maximum(l,1e-30)
class M:
    """mesh accumulator: V,I,N,C(rgb linear),A"""
    def __init__(s): s.V=[];s.I=[];s.N=[];s.C=[];s.A=[];s.o=0
    def add(s,V,I,col,a=1.,N=None,flip=False):
        V=np.asarray(V,float); I=np.asarray(I,int); I=I[:,::-1] if flip else I; N=vnorm(V,I) if N is None else N; col=np.asarray(col,float); a=np.asarray(a,float)
        if col.ndim==2 and len(col)!=len(V): col=np.repeat(col,len(V)//len(col),0)
        if a.ndim==1 and len(a)!=len(V): a=np.repeat(a,len(V)//len(a))
        s.V.append(V); s.I.append(I+s.o); s.N.append(N); s.C.append(np.broadcast_to(np.asarray(col,float),V.shape)); s.A.append(np.broadcast_to(np.asarray(a,float),(len(V),))); s.o+=len(V); return s
    def out(s): return np.concatenate(s.V),np.concatenate(s.I),np.concatenate(s.N),rgba(np.concatenate(s.C),np.concatenate(s.A))
    def arrays(s): return np.concatenate(s.V),np.concatenate(s.I),np.concatenate(s.N),np.concatenate(s.C),np.concatenate(s.A)
    def addM(s,o,R=None,t=(0,0,0),sc=1.):
        V,I,N,C,A=o.arrays(); R=np.eye(3) if R is None else R; s.V.append((V*sc)@R.T+np.asarray(t)); s.I.append(I+s.o); s.N.append(N@R.T); s.C.append(C); s.A.append(A); s.o+=len(V); return s
def gridI(a,b,wrap=False):
    i=np.arange(a-1)[:,None]; j=np.arange(b if wrap else b-1)[None]; j2=(j+1)%b; p=(i*b+j).ravel(); q=(i*b+j2).ravel(); r=((i+1)*b+j).ravel(); s=((i+1)*b+j2).ravel(); return np.concatenate([np.stack([p,r,q],1),np.stack([q,r,s],1)])
def lathe(r,y,n=24,wob=0,seed=0,k=3):
    a=np.linspace(0,2*np.pi,n,endpoint=False); rs=np.random.RandomState(seed); w=1+wob*sum(rs.randn()*np.cos(m*a+rs.rand()*6.28)/m for m in range(2,2+k)); R=np.asarray(r)[:,None]*w[None]; V=np.stack([R*np.cos(a),np.broadcast_to(np.asarray(y)[:,None],R.shape),R*np.sin(a)],-1).reshape(-1,3); return V,gridI(len(r),n,True)
def tube(P,R,n=8):
    P=np.asarray(P,float); R=np.broadcast_to(np.asarray(R,float),(len(P),)); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-12; u=np.cross(T[0],[.3,.1,.9]); u/=np.linalg.norm(u); U=[]
    for t in T: u=u-t*(u@t); u/=np.linalg.norm(u)+1e-12; U.append(u)
    U=np.array(U); W=np.cross(T,U); a=np.linspace(0,2*np.pi,n,endpoint=False); V=P[:,None]+R[:,None,None]*(U[:,None]*np.cos(a)[None,:,None]+W[:,None]*np.sin(a)[None,:,None]); return V.reshape(-1,3),gridI(len(P),n,True)[:,::-1]
def ell(r,c=(0,0,0),nu=24,nv=16,f=None):
    th=np.linspace(0,np.pi,nv); ph=np.linspace(0,2*np.pi,nu,endpoint=False); T,Ph=np.meshgrid(th,ph,indexing='ij'); D=np.stack([np.sin(T)*np.cos(Ph),np.cos(T),np.sin(T)*np.sin(Ph)],-1).reshape(-1,3); V=D*np.asarray(r,float)
    if f is not None: V=f(V,D)
    return V+np.asarray(c,float),gridI(nv,nu,True)[:,::-1]
def box(sz,c=(0,0,0)):
    sx,sy,sz_=np.asarray(sz)/2.; V=[];I=[];N=[]
    for ax in range(3):
        for s in (-1,1):
            n=np.zeros(3);n[ax]=s; u=np.zeros(3);u[(ax+1)%3]=1; w=np.cross(n,u); o=len(V)
            for a,b in ((-1,-1),(1,-1),(1,1),(-1,1)): V.append((n+u*a+w*b)*[sx,sy,sz_]); N.append(n)
            I+=[[o,o+1,o+2],[o,o+2,o+3]]
    return np.array(V)+np.asarray(c),np.array(I),np.array(N)
def leaf(L,W,bend=.3,fold=.15,n=5,shape=.5,tip=1.):
    """blade along +x from origin, up y"""
    t=np.linspace(0,1,n); w=W*np.sin(np.pi*t**shape)**tip; w[-1]=0; w[0]=W*.12; x=L*np.cos(bend*t)*t; y=L*np.sin(bend*t)*t*1.0; V=np.concatenate([np.stack([x,y+fold*w,-w],1),np.stack([x,y,0*w],1),np.stack([x,y+fold*w,w],1)],0).reshape(3,n,3); return V.reshape(-1,3),gridI(3,n)
def rotY(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rotZ(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def rotX(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
_g=np.random.RandomState(99).randn(64,3); 
def vn(V,f=1.,seed=0,o=4):
    """cheap smooth noise from random plane waves"""
    rs=np.random.RandomState(seed); s=0; a=1.
    for k in range(o):
        for j in range(5): d=rs.randn(3); d/=np.linalg.norm(d); s=s+a*np.sin((V@d)*f*6.28*(.7+.6*rs.rand())+rs.rand()*6.28)/5
        f*=2.; a*=.5
    return s
