import numpy as np, rt
from geo import *
from scipy.spatial.transform import Rotation as _Rot
RED=np.array([.60,.018,.010]); BLK=np.array([.012,.011,.013]); CRM=np.array([.80,.74,.58])
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def elytron(side):
    """half dome; hinge near front/midline. side=+1/-1 (z)"""
    nu,nv=150,150; u=np.linspace(0,1,nu); v=np.linspace(0,1,nv); U,Vv=np.meshgrid(u,v,indexing='ij'); a=np.pi*U; b=np.pi/2*Vv # a: front->back over x ; b: midline->side
    x=np.cos(a); s=np.sin(a); y=s*np.cos(b); z=s*np.sin(b); X=.47*np.sign(x)*np.abs(x)**.96-.10; Y=.36*y**.92+.13; Z=side*(.40*z**.95+.004); Z*=1-.06*(x>0)*x; P3=np.stack([X,Y,Z],-1).reshape(-1,3)
    spots=[(.06,.17,.075),(-.14,.24,.085),(-.33,.16,.07)]; px,pz=P3[:,0],np.abs(P3[:,2]); py=P3[:,1]; d=np.full(len(P3),9.)
    for sx,sz,sr in spots:
        sy=.36*np.sqrt(max(0,1-((sx+.10)/.47)**2-(sz/.40)**2))+.13; d=np.minimum(d,np.sqrt((px-sx)**2+(pz-sz)**2*1.+(py-sy)**2)-sr)
    d=np.minimum(d,np.sqrt(((px-.25))**2+(pz)**2*1.2+(py-.30)**2*.4)-.085) # scutellar spot
    k=ss(.006,-.006,d)[:,None]; e=ss(.0,.10,P3[:,1]-.13)[:,None]; C=RED*(.75+.25*e)*(1-k)+BLK*k; seam=ss(.012,.004,np.abs(P3[:,2]))[:,None]; C=C*(1-.7*seam)
    I=gridI(nu,nv); m=M(); m.add(P3,I,C,.30,flip=side>0); P4=P3*[.97,.95,.97]+[0,.002,0]; m.add(P4,I,[.10,.02,.01],.6,flip=side<0); return m
def build():
    g={}
    for s in (1,-1): V,I,N,C=elytron(s).out(); g['el%d'%s]=rt.mesh(V,I,N,C,6,1,1.,40.)
    m=M(); V,I=ell((.455,.19,.345),(-.09,.135,0),160,110); sx=V[:,0]; up=ss(.10,.20,V[:,1]); seg=np.abs(((sx+.60)*7.2)%1-.5)*2; gr=ss(.80,1.,seg); V=V*1.; V[:,1]-=.012*gr*up; tan=np.array([.46,.15,.045]); C=BLK*(1-up[:,None])+(tan*(.35+.65*ss(.30,.05,np.abs(V[:,2])))[:,None]*(1-.88*gr)[:,None]*ss(.22,.05,sx)[:,None]+BLK*ss(.05,.22,sx)[:,None])*up[:,None]; m.add(V,I,C,.45)  # abdomen: dark below, segmented and warm above
    # pronotum
    def pf(V,D): V=V.copy(); V[:,0]-=.10*np.abs(V[:,2])**1.5; return V
    V,I=ell((.135,.185,.255),(.335,.185,0),80,60,pf); w=ss(.14,.17,np.abs(V[:,2]))*ss(.36,.40,V[:,0]+.35*np.abs(V[:,2])); fr=ss(.425,.445,V[:,0])*ss(.10,.06,np.abs(V[:,2]))*0; w=np.clip(w+fr,0,1)[:,None]; m.add(V,I,BLK*(1-w)+CRM*w,.28)
    V,I,N,C=m.out(); g['body']=rt.mesh(V,I,N,C,6,1,1.,40.)
    # head (own transform so she can look)
    h=M(); V,I=ell((.105,.105,.145),(.05,0,0),60,44); w=np.zeros(len(V))
    for sz in (1,-1): w=np.maximum(w,ss(.036,.026,np.linalg.norm((V-[.105,.066,sz*.058])*[1,1,1],axis=1)))
    h.add(V,I,BLK*(1-w[:,None])+CRM*w[:,None],.3)
    for sz in (1,-1): h.add(*ell((.046,.052,.040),(.078,.030,sz*.125),28,20),[.004,.004,.005],.04)
    for sz in (1,-1): h.add(*tube([(.12,-.06,sz*.03),(.165,-.085,sz*.035),(.185,-.12,sz*.02)],[.016,.013,.005],8),BLK*1.5,.4)  # palps
    V,I,N,C=h.out(); g['head']=rt.mesh(V,I,N,C,6,1,1.,40.)
    a=M(); t=np.linspace(0,1,14); P=np.stack([.17*t,.10*np.sin(t*2.2),0*t],1); a.add(*tube(P,.0085+.0115*ss(.72,.9,t)*(1-.4*ss(.95,1,t)),8),[.05,.025,.015],.5); V,I,N,C=a.out(); g['ant']=rt.mesh(V,I,N,C,6,0,1.,40.)
    for nm,r0,r1,b in (('femur',.034,.024,.02),('tibia',.020,.014,.012),('tarsus',.012,.006,.0)):
        l=M(); t=np.linspace(0,1,12); l.add(*tube(np.stack([t,b*np.sin(np.pi*t),0*t],1),(r0+(r1-r0)*t)*np.minimum(1,np.sqrt(np.minimum(t*9+.15,(1-t)*9+.15))),9),BLK*2.2,.72)
        if nm=='tibia':
            rs=np.random.RandomState(1)
            for k in range(16): tt=.15+.8*rs.rand(); an=rs.rand()*6.28; d=np.array([.35,np.cos(an),np.sin(an)]); p0=np.array([tt,0,0]); l.add(*tube([p0,p0+d*.035],[.0022,.0008],4),[.04,.03,.02],.6)
        V,I,N,C=l.out(); g[nm]=rt.mesh(V,I,N,C,6,0,1.,40.)
    w=M(); t=np.linspace(0,1,24); s=np.linspace(0,1,8); T,S=np.meshgrid(t,s,indexing='ij'); ch_=.26*np.sin(np.pi*T**.72)**.7; V=np.stack([-.10*T*T-ch_*(S-.25),.012*np.sin(T*9)*S,.95*T],-1).reshape(-1,3); w.add(V,gridI(24,8),[.5,.4,.3],.2); V,I,N,C=w.out(); g['wing']=rt.mesh(V,I,N,C,11,0,1.,9.)
    v=M()
    for k,(a0,b0) in enumerate(((-.05,.0),(-.02,.12),(.0,.22))): tt=np.linspace(0,.96-.16*k,10); v.add(*tube(np.stack([a0-.10*tt*tt+.03*np.sin(tt*3)-b0*tt*.6,0*tt,.95*tt],1),.0042*(1-.7*tt),5),[.06,.03,.02],.5)
    V,I,N,C=v.out(); g['vein']=rt.mesh(V,I,N,C,6,0,1.,40.); return g
def X(R=None,t=(0,0,0),s=1.):
    A=np.eye(4); A[:3,:3]=(np.eye(3) if R is None else R)*s; A[:3,3]=t; return A
def seg(p,q,up=(0,1,0)):
    d=np.asarray(q)-p; L=np.linalg.norm(d); x=d/L; z=np.cross(x,up); z/=np.linalg.norm(z)+1e-12; y=np.cross(z,x); A=np.eye(4); A[:3,0]=d; A[:3,1]=y*L*0+y; A[:3,2]=z; A[:3,3]=p; return A
HIP=[(.20,.09,.15),(.05,.08,.19),(-.12,.08,.18)]; FOOT=[(.46,0,.40),(.06,0,.58),(-.42,0,.46)]
def ik(h,f,a=.235,b=.27):
    d=f-h; L=np.linalg.norm(d); L2=min(L,.995*(a+b)); u=d/L; x=(a*a-b*b+L2*L2)/(2*L2); y=np.sqrt(max(a*a-x*x,0)); up=np.array([0,1.,0]); n=up-u*(up@u); n/=np.linalg.norm(n); return h+u*x+n*y
def pose(g,M4,ph=0.,stride=0.,look=(0.,0.),lean=0.,ant=0.,open_=0.,beat=None,tuck=0.,ground=None,crouch=0.,fold=0.,face=None):
    """M4: body frame->metres (length units = body length). ph gait phase (cycles), lean pitches body, returns list of parts"""
    out=[]; add=lambda k,A,mask=255,uid=1: out.append((0,g[k],(M4@A)[:3],uid,mask))
    B=X(rotZ(lean),(0,.10-crouch,0)); add('body',B)
    for s in (1,-1):
        Hg=np.array([.27,.27,s*.09]); lg=np.array([-.66,.50,s*.62]); lg/=np.linalg.norm(lg); nn=np.array([.42,.74,-s*.30]); nn-=lg*(nn@lg); nn/=np.linalg.norm(nn); R1=np.stack([-lg,nn,np.cross(-lg,nn)],1); rv=_Rot.from_matrix(R1).as_rotvec(); R=_Rot.from_rotvec(rv*open_).as_matrix(); fl=0 if beat is None else np.sin(beat*2*np.pi)
        A=B@X(None,Hg)@X(R@rotX(s*.03*fl*open_))@X(None,-Hg); add('el%d'%s,A)
        if open_>.02:
            uf=ss(.25,1.,open_); sweep=-s*(1-uf)*1.45; st=(.16+.92*fl)*uf; tw=.55*(0 if beat is None else np.cos(beat*2*np.pi))*uf; R=rotY(sweep)@rotX(-s*st)@rotZ(tw); A=B@X(None,(.10,.27,s*.13))@X(R)@X(np.diag([1,1,s]))@X(s=1.30*(.55+.45*uf)); add('wing',A,4)
    H=B@X(rotY(look[0])@rotZ(look[1]),(.43,.165,0)); add('head',H)
    for s in (1,-1):
        w=.35*np.sin(ant*6.1+s)+.25*np.sin(ant*9.7+2*s); ya,el=.75+.25*np.sin(ant*4.3+s*2),.25+w
        if fold>0: ya=ya*(1-fold)+(2.15+.10*np.sin(ant*4.3+s*2))*fold; el=el*(1-fold)+(.38+.25*w)*fold   # pinned back with the effort
        A=H@X(rotY(-s*ya)@rotZ(el),(.11,.035,s*.07)); add('ant',A)
    Bi=np.linalg.inv(B)
    for k in range(3):
        for s in (1,-1):
            hip=(B@np.array([*HIP[k][:2],s*HIP[k][2],1]))[:3]; p=(ph+(.5 if (k+(s>0))%2 else 0))%1.; fx=0;fy=0
            if stride>0: 
                if p<.6: fx=stride*(.5-p/.6)
                else: q=(p-.6)/.4; fx=stride*(-.5+q); fy=.11*np.sin(np.pi*q)
            f=np.array([FOOT[k][0]+fx,fy+.02,s*FOOT[k][2]]); tk=np.array([HIP[k][0]+[.18,-.1,-.25][k],.02+.0*k,s*.30]); f=f*(1-tuck)+(B@np.array([*tk,1]))[:3]*tuck
            if k==0 and isinstance(ground,tuple) and tuck<.5: # front feet braced on something: (x,y,w)
                f=f*(1-ground[2])+np.array([ground[0],ground[1]+.05*s,s*.20])*ground[2]
            d=np.array([(.09 if k<1 else (-.02 if k==1 else -.10)),-.02,s*.07])
            if k==0 and face is not None: # hands flat on the wood. face: (x0,tan,hand height,grip 0..1) the domino's back face is x=x0+tan*y in the body frame
                x0,tn,hy,gw=face; y=hy+.03*s; c=1/np.sqrt(1+tn*tn); F0=np.array([FOOT[0][0]+fx,fy+.02,s*FOOT[0][2]]); F0[0]=min(F0[0],x0-.13); P=np.array([x0+tn*y-.045/c,y,s*.21]); f=F0*(1-gw)+P*gw+np.array([-.05,0,0])*np.sin(np.pi*gw); d=d*(1-gw)+np.array([tn*c*.075+.027*c,c*.075-.027*tn*c,s*.045])*gw
            kn=ik(hip,f); kn=kn+np.array([0,0,s*.03]); add('femur',seg(hip,kn)); add('tibia',seg(kn,f)); add('tarsus',seg(f,f+d))
    return out
