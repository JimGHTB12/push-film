import numpy as np, time, torch
import rt, chain as ch, terrain as te, cam, scene, assets as A, build as B, bug, populate as PO
from geo import *
RS=np.random.RandomState
h0=ch.H0
def ss(a,b,x): t=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return t*t*(3-2*t)
def U0(o): # local coords of the first frame (units of h0) -> metres
    h,p,f,r=cam.frame(0); return p+h*(f*o[0]+r*o[1]+np.array([0,1.,0])*o[2])
# ---------------------------------------------------------------- ladybug performance
BL=.0076/h0; XP=-.16-.585*BL   # body centre when her face is on the domino
T_HOME=cam.T_HOME; T_OPEN=T_HOME+5.0; T_OFF=T_HOME+6.5
from scipy.interpolate import PchipInterpolator as PI
_x=PI([-5,0,2.0,2.9,3.7,4.0,6.35,6.55,6.75,7.1,7.6,7.95,8.15,8.45,8.9,9.40,10.2,10.6,11.6,30,200],[-1.75,-1.62,-1.50,-1.50,-1.46,-1.42,XP-.01,XP,XP+.02,XP-.06,XP-.07,XP-.01,XP+.05,XP-.03,XP-.05,XP+.0,XP+.17,XP+.23,XP+.10,XP+.10,XP+.10])
_yaw=PI([-5,2.3,3.9,T_HOME-1,T_HOME+1.8,T_HOME+3.4,300],[-.42,-.42,0,0,0,-1.30,-1.30])   # faces the slab, then the domino, then the sun
_z=PI([-5,0,2.2,4.4,6.3,300],[.30,.22,.16,.06,0,0])
_wd=np.linspace(-5,140,14501); _dist=np.concatenate([[0],np.cumsum(np.hypot(np.diff(_x(_wd)),np.diff(_z(_wd)))+np.abs(np.diff(_yaw(_wd)))*.12)])
_GY=None
def _gy(x,z):
    global _GY
    if _GY is None:
        from scipy.interpolate import RegularGridInterpolator as RG
        gx=np.linspace(-2.2,.6,113); gz=np.linspace(-.5,.6,45); P_=np.array([[U0((a,b,0)) for b in gz] for a in gx]); _GY=RG((gx,gz),te.hz(P_[...,0].ravel(),P_[...,2].ravel()).reshape(113,45),bounds_error=False,fill_value=None)
    return float(_GY((x,z)))
_cs=PI([-7.8,-6.2,-4.85,-4.35,-3.0,-1.2,.5],np.array([[.30,.10,.085],[.16,.075,.095],[.006,-.005,.125],[-.005,-.009,.140],[-.085,.055,.33],[-.16,.135,.85],[-.20,.20,1.9]]))
def crossing(t,pos):
    'the way out: she passes exactly between the lens and the sun (angles off the sun in radians, distance in metres)'
    x=t-cam.T_END; w=float(ss(-7.6,-6.0,x))
    if w<=0: return pos
    ax,ay,D=_cs(x); c=cam.base(t); s=cam.SUN; r=np.cross(s,[0,1.,0]); r/=np.linalg.norm(r); u=np.cross(r,s); d=s+r*ax+u*ay; d/=np.linalg.norm(d); gy=_gy(float(_x(t)),float(_z(t))); q=c['pos']+d*D-np.array([0,gy+.0022,0]); return pos*(1-w)+q*w
# ---- the push, as seen: what the lens shows between T_A and T_B. The path above stays the score (footsteps, focus, planting); here her body answers to the real face of the domino
T_A,T_B=5.60,11.55
_G=PI([5.60,6.15,6.45,6.58,6.76,6.86,7.12,7.60,7.92,8.04,8.21,8.32,8.60,8.95,9.32,9.50,9.70,10.28,10.50,10.80,11.2,12],[.20,.078,.052,.046,.003,.004,.060,.066,.056,.048,.002,.004,.054,.064,.046,.024,.002,.002,.012,.060,.10,.10])   # daylight between forehead and wood (units of h0)
def xlim(t,cs,gy):
    'furthest body position (h0) at which her head just touches domino 0. cs: circles (x,y,r) of the head outline from the body origin (h0)'
    th=ch.angles(t)[0]; c,s=np.cos(th),np.sin(th); L=[]
    for cx,cy,r in cs:
        Y=gy/h0+cy; yf=((Y+r*s)-ch.TH*s)/c   # where on the back face it touches, measured from the lower edge
        if yf>=0: L.append(-ch.TH/c+Y*s/c-r/c-cx); continue
        ex,ey=-ch.TH*c,ch.TH*s   # below the lifted edge: touch the edge itself, or pass underneath
        if abs(ey-Y)<r: L.append(ex-np.sqrt(r*r-(ey-Y)**2)-cx)
    return (min(L) if L else 9.),th
HEADC=((.05,0,.1065),(.165,-.085,.0150),(.185,-.12,.0075),(.12,-.06,.0175))   # skull, then the mouthparts
def effort(t,x,z,look,lean,crouch):
    'x offset (h0), head, antennae and hands for the visible push'
    w=float(ss(T_A,6.15,t)*ss(T_B,11.15,t)); bow=float(ss(5.7,6.3,t)*ss(11.0,10.45,t)); hit=max([np.exp(-((t-q)/d)**2) for q,d in ((6.78,.16),(8.22,.18))]+[float(ss(9.35,9.75,t)*ss(10.7,10.3,t))])
    look=[look[0]*(1-.9*bow),look[1]*(1-bow)-bow*(.30+.10*hit)]; B=bug.X(bug.rotZ(lean),(0,.10-crouch,0)); H=B@bug.X(bug.rotY(look[0])@bug.rotZ(look[1]),(.43,.165,0)); cs=[((H@np.array([x_,y_,0,1.]))[0]*BL,(H@np.array([x_,y_,0,1.]))[1]*BL,r_*BL) for x_,y_,r_ in HEADC]
    gy=_gy(x,z); xl,th=xlim(t,cs,gy); dx=w*(min(xl-float(_G(t)),xl)-x); xv=x+dx; gy=_gy(xv,z); c,tn=np.cos(th),np.tan(th)
    face=((-ch.TH/c+gy/h0*tn-xv)/BL,tn,.27,float(ss(6.0,6.42,t)*ss(10.62,10.34,t))); return dx,gy,look,bow*(.78+.22*float(hit)),face
def bugstate(t):
    a=ch.hdg(0); x=float(_x(t)); z=float(_z(t)); yw=float(_yaw(t)); L=BL*h0; mv=np.interp(t+.02,_wd,_dist)-np.interp(t-.02,_wd,_dist); stride=.26*min(1,mv/.04/.16); ph=np.interp(t,_wd,_dist)/(.26*BL*1.65)
    pos=U0((x,z,0)); fl=max(0,t-T_OFF); up=0
    op=float(ss(T_OPEN,T_OPEN+.55,t)); dirw=cam.SUN*[1,0,1]; dirw/=np.linalg.norm(dirw); pitch=0
    gy=_gy(x,z)
    if fl>0:
        s=fl; rise=h0*(.22*s**1.25+.052*s**2.1); fw=h0*(.10*s**1.6+.30*max(s-1.0,0)**2.05); pos=pos+dirw*fw+np.array([0,rise,0])+h0*.10*np.array([np.sin(s*5.1),.5*np.sin(s*7.3),np.cos(s*4.3)])*min(1,s); pos=crossing(t,pos); pitch=.45*min(1,s*2)
    lean=.0; look=[.25*np.sin(t*.9)+.15*np.sin(t*2.3),.10*np.sin(t*1.3)]
    push=max([np.exp(-((t-q)/w)**2) for q,w in ((6.72,.22),(8.18,.26))]+[float(ss(9.3,9.7,t)*ss(10.6,10.2,t))]); lean=.05*push; crouch=.035*push
    if t<4: look[0]+=.75*ss(.3,1.2,t)*ss(3.6,2.6,t); look[1]+=.25*ss(.6,1.5,t)*ss(3.6,2.6,t)
    if 10.3<t<40: look[1]+=.35*ss(10.3,11.2,t)
    if t>T_HOME-2: look[1]+=.30*ss(T_HOME+2.2,T_HOME+3.4,t); crouch=-.02*ss(T_HOME+3,T_HOME+4.5,t)
    af=a+yw; f=np.array([np.cos(af),0,np.sin(af)]); u=np.array([0,1.,0]); r=np.cross(f,u); c,s=np.cos(pitch),np.sin(pitch); F=f*c+u*s; Up=u*c-f*s; M=np.eye(4); M[:3,0]=F*L; M[:3,1]=Up*L; M[:3,2]=r*L; M[:3,3]=pos+[0,gy,0]; th=ch.angles(t)[0] if t<11 else 0
    gr=((.60+.02,.28,float(ss(6.1,6.5,t)*ss(10.5,10.25,t))*.95)) if t<11 else None
    if T_A<t<T_B:
        dx,gv,lk,fo,fc=effort(t,x,z,look,lean,crouch); M[:3,3]=pos+f*(h0*dx)+[0,gv,0]
        return M,dict(ph=ph,stride=stride,look=lk,lean=lean,ant=t*1.1,open_=op,beat=None,tuck=0.,ground=None,crouch=crouch,fold=fo,face=fc),pos
    return M,dict(ph=ph,stride=stride if fl<=0 else 0,look=look,lean=lean,ant=t*1.1,open_=op,beat=(t*47. if op>.35 else None),tuck=float(min(1,fl*3)),ground=gr,crouch=crouch),pos
# ---------------------------------------------------------------- population
def domino_body(i,rich):
    st=scene.style(i); n=(44,260,130) if rich else (20,80,40); rad=.010 if st<3 else .014; V,I,N=scene.rbox(*n,rad=rad)
    if st>=2:
        q=torch.tensor(V*[1,1,1],device='cuda',dtype=torch.float64); s=i*7.7; amp={2:.0012,3:.0024,4:.0034,5:.0036,6:.0022}[st]; f={2:9,3:14,4:9,5:9,6:7}[st]
        d=te.fbm(q[:,0]*f+s,q[:,1]*f*.8,q[:,2]*f-s,6).cpu().numpy()*amp*2; cr=te.fbm(q[:,0]*5-s,q[:,1]*5+s,q[:,2]*5,5,ridge=True).cpu().numpy(); d-=amp*2.6*ss(.62,.95,cr); edge=np.sort(np.stack([np.abs(np.abs(V[:,0]+ch.TH/2)-ch.TH/2),np.minimum(V[:,1],1-V[:,1]),np.abs(np.abs(V[:,2])-ch.W/2)],1),1)[:,1]; ch_=te.fbm(q[:,0]*22+s,q[:,1]*22,q[:,2]*22,4).cpu().numpy(); d-=amp*5*ss(.03,.0,edge)*ss(-.05,.4,ch_); V=V+N*d[:,None]; 
        # keep pips and groove flat-ish: handled in shader; recompute normals
        N2=vnorm(V,I); N=np.where((N2*N).sum(1,keepdims=True)>.2,N2,N); N/=np.linalg.norm(N,axis=1,keepdims=True)
    return V,I,N
def build(quality=1.,rich=True):
    t0=time.time(); W=scene.World(quality); S=PO.scatter; rs=RS(11)
    ms=[A.moss(i) for i in range(12)]; sp=[A.spore(i) for i in range(5)]; pb=[A.pebble(i) for i in range(6)]+[A.pebble(9,(.30,.24,.18)),A.pebble(10,(.10,.10,.12))]; sh=[A.shroom(i,i%4) for i in range(8)]; dw=[A.dew()]; gr=[A.grass(i) for i in range(8)]; cl=[A.clover(i) for i in range(6)]; fe=[A.fern(i) for i in range(4)]
    S(W,ms,-4,7.5,.0020,(.0035,.0080),1,phmin=.18,clump=(.02,.75,1.),name='moss',relmax=.62); S(W,ms,-3,6,.0030,(.0012,.0026),2,phmin=.05,name='mosslow',relmax=.16,clump=(.012,.45,1.))
    S(W,sp,-1,7,.009,(.010,.020),3,phmin=.2,name='spore'); S(W,pb,-6,9,.0032,(.0003,.0015),4,name='grit',sink=.2,tilt=.5,sight=False); S(W,pb,1,12,.03,(.003,.015),5,phmin=.2,name='pebble',sink=.25,tilt=.4)
    S(W,sh,.6,9,.030,(.012,.045),6,phmin=.26,name='shroom',clump=(.05,.45,1.),tilt=.12); S(W,cl,3,11,.045,(.03,.07),7,phmin=.26,clump=(.2,.5,1.),name='clover'); S(W,dw,-5,3,.0035,(.00012,.00055),11,name='dew',sink=0,tilt=0,sight=False)
    S(W,gr,4.5,15,.030,(.05,.20),8,phmin=.22,name='grass',clump=(.5,.65,1.),relmax=.8); S(W,gr,9,17,.16,(.15,.45),28,phmin=.24,name='tallgrass',clump=(3.,.4,1.),relmax=.5); S(W,fe,7.5,17,.55,(.3,.75),9,phmin=.3,name='fern',clump=(3,.6,1.)); S(W,sh,8,17,.8,(.2,1.1),10,phmin=.3,name='bigshroom',clump=(2.,.5,1.)); S(W,pb,10,19,1.6,(.05,.4),12,phmin=.22,name='stone',sink=.3,tilt=.4)
    # village and city
    ho=[B.house(i) for i in range(10)]; po=[B.lamppost()]; tr=[B.tree(i,10.,i) for i in range(5)]; co=[B.conifer(i,12.) for i in range(4)]; fo=[B.folk(i) for i in range(10)]
    face=lambda x,z,u,p,r: np.arctan2(z,x)+np.where(p>0,-np.pi/2,np.pi/2)*(.85+.3*r.rand(len(x)))   # look toward the way
    S(W,po,12.2,22,5.5,(.9,1.1),20,phmin=.21,ph=(-.5,.5),name='post',tilt=.02,up=True,yaw=face,relmax=1.2); S(W,po,17,24.5,16,(1.,1.2),21,phmin=.3,name='post2',tilt=.02,up=True)
    S(W,ho,14.6,20,10.5,(.75,1.0),22,phmin=.30,name='house',tilt=0,up=True,slope=.45,relmax=1.3,clump=(50,.62,1.)); S(W,ho,20,25.8,11.5,(.9,1.35),23,phmin=.26,name='cityhouse',tilt=0,up=True,slope=.5,clump=(160,.80,1.)); 
    tw=[B.tower(i,60.) for i in range(14)]; S(W,tw,19.8,25.8,42,(.35,.95),24,phmin=.34,name='tower',tilt=0,up=True,slope=.5,relmax=.75,clump=(220,.66,1.)); S(W,tw,22.5,25.5,120,(1.2,2.2),25,phmin=.45,name='bigtower',tilt=0,up=True,slope=.5,relmax=.8)
    S(W,tr,15,24,14,(.5,1.15),26,phmin=.28,name='tree',tilt=.03,up=True,relmax=1.0,clump=(40,.35,1.)); S(W,sh,15,26,26,(5.,17.),27,phmin=.30,name='treeshroom',tilt=.06,up=True,relmax=.7,clump=(70,.45,1.))
    S(W,fo,12.4,23.5,2.6,(.85,1.1),29,phmin=.185,ph=(-.36,.36),name='folk',tilt=0,up=True,yaw=face,relmax=.9,sight=False,camk=.05,clump=(8.,.55,1.))
    # countryside, forest, mountains
    grove=[]
    for g in range(4):
        r=RS(50+g); n=26; I=rt.insts(2*n); R=70.; xy=R*np.sqrt(r.rand(n))[:,None]*np.stack([np.cos(q:=r.rand(n)*6.28),np.sin(q)],1)
        for k in range(n):
            a=co[r.randint(4)]; s=.8+.9*r.rand(); M_=np.zeros((3,4)); M_[:,:3]=rotY(r.rand()*6.28)*s; M_[:,3]=[xy[k,0],0,xy[k,1]]
            for j in range(2): I['xf'][2*k+j]=M_; I['id'][2*k+j]=a.parts[j][0]; I['uid'][2*k+j]=r.randint(1<<27)
        grove.append(A.Asset([(rt.group(I),255,1)],18,R))
    S(W,co,17.5,27.5,9.,(.6,1.5),30,phmin=.34,name='conifer',tilt=.03,up=True,relmax=.7,slope=.9,clump=(120,.22,1.)); S(W,grove,27,32.2,95,(.9,1.3),31,phmin=.2,name='grove',tilt=0,slope=.75,hmax=1700,hmin=4,clump=(900,.55,1.),sight=False); S(W,sh,24,30,120,(20,70),32,phmin=.26,name='titanshroom',tilt=.08,up=True,relmax=.35,clump=(500,.45,1.),lampr=1.)
    S(W,pb,19,31,60,(3,26),33,phmin=.2,name='crag',sink=.35,tilt=.5,relmax=.12); S(W,ho,25.8,29.5,40,(1.,1.5),34,phmin=.22,name='farm',tilt=0,up=True,slope=.4,clump=(700,.15,1.))
    print('populated',round(time.time()-t0,1),PO.CNT)
    # domino bodies + dressing
    for i in range(ch.N+1):
        if i<14: continue
        V,I,N=domino_body(i,rich); g=rt.mesh(V,I,N,None,3); L=[(np.eye(4)[:3],0,g,i,255)]; hm=ch.h[i]; r=RS(700+i)
        if 18<=i<=33:
            m,em=B.ladder(i,hm); V,I,N,C=m.out(); L.append((np.eye(4)[:3],0,rt.mesh(V,I,N,C,0,1,1,30.),i,255)); V,I,N,C=em.out(); L.append((np.eye(4)[:3],0,rt.mesh(V,I,N,C,4,1,1,9.),i,2))
        if 15<=i<=30:
            n=int(np.clip(60*(hm/30)**.7,50,1600)); cand=tr+co if hm>15 else fe+gr
            for k in range(n):
                a=cand[r.randint(len(cand))]; s=(.55+.6*r.rand())*(min(1.,.05*hm/ (8. if hm>15 else .8)) if hm>15 else .045*hm); M_=np.zeros((3,4)); M_[:,:3]=rotY(r.rand()*6.28)*s/hm; M_[:,3]=[-ch.TH*(.08+.84*r.rand()),.998,(r.rand()-.5)*.47]
                for part in a.parts: L.append((M_,0,part[0],r.randint(1<<27),255))
        I=rt.insts(len(L)); I['xf']=np.array([l[0] for l in L]); I['kind']=[l[1] for l in L]; I['id']=[l[2] for l in L]; I['uid']=[l[3] for l in L]; I['mask']=[l[4] for l in L]; W.domgroup[i]=rt.group(I)
    actors(W,pb,sh); W.finish(); print('built in',round(time.time()-t0,1)); return W
# ---------------------------------------------------------------- things that move
def actors(W,pb,sh):
    bg=bug.build(); state=lambda t:bugstate(t)
    def a_bug(t,c):
        if c['S']>h0*60: return None
        M,k,_=state(t); return bug.pose(bg,M,**k)
    W.extra.append(a_bug)
    # day flowers: buds all night, opening when the light arrives
    NS=28; fl=[[B.flower(s,k/(NS-1)) for k in range(NS)] for s in range(4)]; r=RS(5); F=[]
    for k in range(110):
        d=r.rand(); x=-9+22*r.rand(); z=-4.5-16*d if r.rand()<.8 else 5+9*r.rand(); p=U0((x,z,0)); y=float(te.hz([p[0]],[p[2]])[0]); F.append((np.array([p[0],y-.001,p[2]]),h0*(3.4+4.5*r.rand()+d*3),r.rand()*6.28,r.randint(4),r.rand(),r.randint(1<<26)))
    Fp=np.array([f[0] for f in F]); kf=PO.opening(Fp[:,0],Fp[:,1],Fp[:,2],np.array([f[1]*.3 for f in F]),np.array([f[1] for f in F]))&PO.clear_cam(Fp[:,0],Fp[:,1],Fp[:,2],np.array([f[1]*.3 for f in F]),np.array([f[1] for f in F]),.25); kf&=PO.sightline(Fp[:,0],Fp[:,1],Fp[:,2],np.array([f[1]*.32 for f in F]),np.array([f[1] for f in F])); F=[f for f,k in zip(F,kf) if k]
    def a_flower(t,c):
        if c['S']>2.: return None
        o=[]
        for p,s,yw,kd,ph,uid in F:
            op=float(ss(T_HOME+.9+1.6*ph,T_HOME+3.6+1.8*ph,t)); k=int(round(op*(NS-1))); sw=.03*np.sin(t*1.1+ph*9); R=rotY(yw)@rotZ(sw); M_=np.zeros((3,4)); M_[:,:3]=R*s; M_[:,3]=p
            for g in fl[kd][k]: o.append((0,g,M_,uid,255))
        return o
    W.extra.append(a_flower)
    # debris thrown by each strike
    ND=90; r=RS(8); dv=np.stack([r.randn(ND)*.5+.5,1.0+1.5*r.rand(ND),r.randn(ND)*.9],1); dp=np.stack([-.05+.25*r.rand(ND),.03*r.rand(ND),(r.rand(ND)-.5)*.5],1); ds=.004+.016*r.rand(ND)**3; dr=r.randn(ND,3); dg=r.randint(0,len(pb),ND); pid=np.array([a.parts[0][0] for a in pb])
    def a_debris(t,c):
        O=[]
        for i in range(ch.N):
            x=(t-ch.TI[i+1])/ch.dT[i]
            if x<=0 or x>3.2 or ch.h[i]/c['S']<.05: continue
            h=ch.h[i]; G=3.6; p=dp*1.; v=dv*.85; y=p[:,1]+v[:,1]*x-.5*G*x*x; land=(v[:,1]+np.sqrt(v[:,1]**2+2*G*p[:,1]))/G; xx=np.minimum(x,land); y=p[:,1]+v[:,1]*xx-.5*G*xx*xx; fade=1-ss(2.2,3.2,x); q=np.stack([p[:,0]+v[:,0]*xx,y,p[:,2]+v[:,2]*xx],1)
            a=ch.yaw[i+1]; f=np.array([np.cos(a),0,np.sin(a)]); rr=np.array([-np.sin(a),0,np.cos(a)]); b=ch.p[i+1]-np.exp(1j*a)*ch.TH*ch.h[i+1]; base=np.array([b.real,0,b.imag]); pos=base+h*(q[:,:1]*f*-1+q[:,2:]*rr+q[:,1:2]*[0,1.,0]); M_=np.zeros((ND,3,4)); s=ds*h*fade*(1. if i<30 else .6)
            an=dr*(xx*4)[:,None]; cx,sx=np.cos(an[:,0]),np.sin(an[:,0]); cy,sy=np.cos(an[:,1]),np.sin(an[:,1]); R=np.zeros((ND,3,3)); R[:,0,0]=cy; R[:,0,2]=sy; R[:,1,0]=sx*sy; R[:,1,1]=cx; R[:,1,2]=-sx*cy; R[:,2,0]=-cx*sy; R[:,2,1]=sx; R[:,2,2]=cx*cy; M_[:,:,:3]=R*s[:,None,None]; M_[:,:,3]=pos; O.append((M_,pid[dg],np.arange(ND)+i*1000))
        if not O: return None
        n=sum(len(o[0]) for o in O); return np.concatenate([o[0] for o in O]),0,np.concatenate([o[1] for o in O]),np.concatenate([o[2] for o in O]),255
    W.extra.append(a_debris)
    # sky lanterns released as the giants fall
    pl=B.paperlantern(); r=RS(21); NL=1100; lu=16.6+9.4*r.rand(NL); lp=np.where(r.rand(NL)<.6,-1,1)*(.26+.75*r.rand(NL)**1.5); lx,lz=PO.xz(lu,lp); ly=te.hz(lx,lz); lt=np.interp(lu,np.arange(ch.N+1),ch.TI)-2.5+r.randn(NL)*2.2; lh=ch.H0*ch.RS**lu; ls=np.clip(lh*.007,.45,1.5); lph=r.rand(NL)*6.28
    def a_lant(t,c):
        x=t-lt; k=(x>0)&(x<26)&(lh/c['S']>.01)&(lh/c['S']<60)
        if t>cam.T_DIVE-3 or not k.any(): return None
        x=x[k]; n=len(x); rise=lh[k]*(.030*x+.0016*x*x); M_=np.zeros((n,3,4)); s=ls[k]*ss(0,.8,x)*ss(26,23,x); M_[:,0,0]=M_[:,1,1]=M_[:,2,2]=s; M_[:,0,3]=lx[k]+lh[k]*.03*np.sin(x*.4+lph[k]); M_[:,1,3]=ly[k]+1.+rise; M_[:,2,3]=lz[k]+lh[k]*.03*np.cos(x*.33+lph[k]); dc=np.linalg.norm(M_[:,:,3]-c['pos'],axis=1)/c['S']; M_[:,:,:3]*=ss(.55,1.0,dc)[:,None,None]+1e-6; return M_,0,np.full(n,pl),np.arange(n)+5,2
    W.extra.append(a_lant)
    # birds leave the towers of stone as they go
    NBF=12; bm=np.array([B.bird(2*np.pi*k/NBF) for k in range(NBF)]); r=RS(31); FL=[(i,r.randn(260,3),r.rand(260,4)) for i in (18,20,22,24,26,28)]
    def a_bird(t,c):
        O=[]
        for i,n3,r4 in FL:
            x=(t-ch.TI[i]-.15*ch.dT[i]-r4[:,0]*.6*ch.dT[i]); h=ch.h[i]
            if x.max()<=0 or x.min()>9 or h/c['S']<.1: continue
            k=x>0; x=x[k]; q=n3[k]; w=r4[k]; n=len(x); a=ch.yaw[i]; f=np.array([np.cos(a),0,np.sin(a)]); rr=np.array([-np.sin(a),0,np.cos(a)]); p=ch.p[i]; base=np.array([p.real,0,p.imag]); sp=.16*h*(1+.35*q[:,0]); st=base+f*(-.08*h)+rr*((w[:,1]-.5)*.5*h)[:,None]+np.array([0,1.,0])*(h*(1-.5*w[:,2]**2))[:,None]; sg=np.where(w[:,3]<.5,-1,1); an=.5+.25*q[:,1]+.35*np.sin(x*.8+q[:,2]); d=rr*(sg*np.cos(an*.8))[:,None]-f*np.sin(an)[:,None]*.6+np.array([0,1.,0])*(.42+.18*q[:,2]*.5)[:,None]; pos=st+d*(sp*x)[:,None]+h*.02*np.stack([np.sin(x*3+q[:,0]*5),np.sin(x*2.2+q[:,1]*5),np.cos(x*2.7+q[:,2]*5)],1); d/=np.linalg.norm(d,axis=1,keepdims=True); U=np.array([0,1.,0])-d*d[:,1:2]; U/=np.linalg.norm(U,axis=1,keepdims=True); G=np.cross(d,U); s=h*.011*(1+.3*w[:,0])*ss(0,.15,x)*ss(9,8,x); M_=np.zeros((n,3,4)); M_[:,:,0]=d*s[:,None]; M_[:,:,1]=U*s[:,None]; M_[:,:,2]=G*s[:,None]; M_[:,:,3]=pos; O.append((M_,bm[((__import__('clock').amb(t)*(2.6+w[:,0])+q[:,0])*NBF).astype(int)%NBF],np.arange(n)+i*999))
        if not O: return None
        return np.concatenate([o[0] for o in O]),0,np.concatenate([o[1] for o in O]),np.concatenate([o[2] for o in O]),255
    W.extra.append(a_bird)
    sph=rt.mesh(*(lambda V,I:(V,I,V))(*ell((1.,1.,1.),(0,0,0),40,28)),rt.rgba(np.tile([1.,.62,.22],(40*28,1))),4,0,1.,260.)
    def a_spark(t,c):
        q=scene.spark(t)
        if q is None: return None
        M_=np.zeros((3,4)); M_[:,:3]=np.eye(3)*q[1]; M_[:,3]=q[0]; return [(0,sph,M_,3,2)]
    W.extra.append(a_spark)
    # sky medusae drifting in the dark valleys
    je=B.jelly(); r=RS(41); J=[]
    for k in range(34):
        u=25.5+8.5*r.rand(); side=-1 if r.rand()<.68 else 1; J.append((u,side*(.62+1.5*r.rand()**1.3),.35+1.0*r.rand(),(.045+.13*r.rand()**2),r.rand()*6.28,r.randint(1<<26)))
    def a_jelly(t,c):
        import clock; o=[]; ta=clock.amb(t)
        for u,lat,alt,sz,ph,uid in J:
            h,p,f,rr=cam.frame(u); 
            if h/c['S']<.03 or h/c['S']>80: continue
            tt=t-np.interp(u,np.arange(ch.N+1),ch.TI); pl_=np.sin(ta*1.15+ph); flee=.35*ss(0,5,tt); y=alt+.05*np.sin(ta*.35+ph)+.012*np.sin(ta*1.15+ph-1.)+flee*.5; pos=p+rr*(lat*(1+flee*.5))*h+f*(.12*np.sin(ta*.13+ph))*h+np.array([0,y*h,0]); s=sz*h; a=.18*np.sin(ta*.3+ph); R=rotY(ph+ta*.05)@rotZ(a)
            D=np.diag([1+.10*pl_,1-.15*pl_,1+.10*pl_]); M_=np.zeros((3,4)); M_[:,:3]=R@D*s; M_[:,3]=pos; o.append((0,je.parts[0][0],M_,uid,4)); D2=np.diag([1+.10*pl_,1+.05*np.sin(ta*1.15+ph-1.2),1+.10*pl_]); M2=M_.copy(); M2[:,:3]=R@D2*s; o.append((0,je.parts[1][0],M2,uid,4))
        return o
    W.extra.append(a_jelly)
    def puffs(t,c):
        o=[]; S=c['S']
        for i in range(ch.N-1,-1,-1):
            h=ch.h[i]; q=h/S
            if q<.07 or q>9: continue
            for kind in (0,1):
                t0=ch.TI[i+1]+(0 if kind==0 else .95*ch.dT[i]); x=(t-t0)/ch.dT[i]
                if x<=0 or x>4.5: continue
                g=1-np.exp(-x*1.6); a=ch.yaw[i+1]; b=ch.p[i+1]-np.exp(1j*a)*ch.TH*ch.h[i+1]; tint=(.62,.50,.38) if i<26 else ((.86,.90,.98) if i<31 else (.92,.95,1.)); fade=np.exp(-x*.95)*ss(0,.06,x)
                if kind==0: o.append(((b.real,0.,b.imag),h*(.22+.55*g),h*(.06+.20*g),9*fade/max(q,.3),x,i*3.1,tint,1.))
                else: m=ch.p[i]+(ch.p[i+1]-ch.p[i])*.55; o.append(((m.real,0.,m.imag),h*(.45+.55*g),h*(.05+.16*g),8*fade/max(q,.3),x,i*5.3+1,tint,1.))
        return sorted(o,key=lambda p:-p[3]*p[1])[:12]
    W.pufff=puffs
