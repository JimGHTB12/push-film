"""houses, towers, trees, folk, creatures"""
import numpy as np, rt
from geo import *
from scipy.interpolate import PchipInterpolator as PCH
from assets import Asset, part, ssn
WARM=np.array([1.,.55,.20])
def quad(m,p,col,a): p=np.asarray(p,float); n=np.cross(p[1]-p[0],p[3]-p[0]); n/=np.linalg.norm(n)+1e-12; m.add(p,[[0,1,2],[0,2,3]],col,a,N=np.tile(n,(4,1)))
def bx(m,sz,c,col,a): V,I,N=box(sz,c); m.add(V,I,col,a,N=N)
def gable(mw,mr,w,d,h,rh,x=0,z=0,y=0,wall=(.42,.36,.28),roof=(.16,.07,.045),ov=.45,rs=None,beams=True):
    """ridge along z. walls into mw (facade), roof into mr"""
    bx(mw,(w,h,d),(x,y+h/2,z),wall,1.); 
    for s in (1,-1):
        zz=z+s*d/2; V=np.array([[x-w/2,y+h,zz],[x+w/2,y+h,zz],[x,y+h+rh,zz]]); mw.add(V,[[0,1,2]] if s>0 else [[0,2,1]],wall,0.3,N=np.tile([0,0,s],(3,1)))
    L=np.hypot(w/2+ov,rh*(1+ov/(w/2))); th=np.arctan2(rh,w/2)
    for s in (1,-1):
        n=9
        for k in range(n): # courses of tiles as thin steps
            q=(k+.5)/n; cx=(w/2+ov)*(1-q)*s; cy=y+h+rh-(1-q)*(rh+ov*rh/(w/2)); V,I,N=box((L/n*1.25,.10,d+2*ov),(0,0,0)); R=rotZ(-s*th+ -s*.06); mr.add(V@R.T+[x+cx,cy+.10,z],I,np.array(roof)*(.75+.5*(rs.rand() if rs else .5)),.75,N=N@R.T)
    bx(mr,(.28,.22,d+2*ov),(x,y+h+rh+.16,z),np.array(roof)*.6,.8)
    if beams:
        bc=(.06,.035,.02)
        for sx in (-1,1):
            for sz in (-1,1): bx(mr,(.24,h,.24),(x+sx*w/2,y+h/2,z+sz*d/2),bc,.8)
        for yy in (h*.5,h-.1):
            bx(mr,(w+.2,.18,.06),(x,y+yy,z+d/2+.04),bc,.8); bx(mr,(w+.2,.18,.06),(x,y+yy,z-d/2-.04),bc,.8); bx(mr,(.06,.18,d+.2),(x+w/2+.04,y+yy,z),bc,.8); bx(mr,(.06,.18,d+.2),(x-w/2-.04,y+yy,z),bc,.8)
def house(seed):
    rs=np.random.RandomState(seed); mw=M(); mr=M(); w=4.5+2*rs.rand(); d=6+3*rs.rand(); h=3.0+(3.0 if rs.rand()<.6 else 0); wc=[(.50,.42,.31),(.42,.30,.22),(.46,.45,.42),(.36,.27,.24)][seed%4]; rc=[(.15,.055,.035),(.09,.085,.11),(.17,.09,.04),(.06,.10,.09)][(seed//2)%4]; bx(mr,(w+.5,.7,d+.5),(0,.2,0),(.14,.135,.13),.9); gable(mw,mr,w,d,h,w*.62,0,0,.5,wc,rc,rs=rs)
    if rs.rand()<.75: gable(mw,mr,w*.7,w*.9,h*.72,w*.5,w*.65,(rs.rand()-.5)*d*.4,.3,wc,rc,rs=rs)
    cx=-w*.25; bx(mr,(.8,w*.62+1.6,.8),(cx,h+.5+w*.4,d*.25),(.15,.10,.08),.9); bx(mr,(1.0,.2,1.0),(cx,h+.5+w*.4+(w*.62+1.6)/2,d*.25),(.10,.08,.07),.9)
    bx(mr,(1.2,2.2,.12),(0.2,1.4,d/2+.06),(.10,.05,.025),.6); bx(mr,(1.7,.15,1.2),(.2,2.75,d/2+.6),rc,.8); em=M(); V,I=ell((.16,.22,.16),(1.15,2.3,d/2+.45),12,10); em.add(V,I,WARM,1.); bx(mr,(.05,.05,.5),(1.15,2.6,d/2+.25),(.02,.02,.02),.5)
    return Asset([part(mw,7,0,.22,1.35),part(mr,0,1,1,1.5),part(em,4,1,1,6.,2)],h+w*.7,max(w,d)*.75,[((1.15,2.3,d/2+.5),.18,WARM*9),((0,1.6,d/2+2.2),.5,WARM*.6),((w/2+1.8,1.8,0),.5,WARM*.5)])
def tower(seed,H=60.):
    rs=np.random.RandomState(seed); mw=M(); mr=M(); em=M(); R=H*(.085+.05*rs.rand()); y=0; lam=[]; wc=np.array([(.44,.36,.28),(.36,.34,.36),(.42,.28,.21),(.30,.33,.37)][seed%4]); rc=np.array([(.05,.16,.14),(.14,.05,.035),(.08,.08,.13),(.22,.15,.05)][(seed//3)%4]); nt=3+rs.randint(0,3); rnd=rs.rand()<.55; ns=24 if rnd else [4,6,8][rs.randint(3)]
    for k in range(nt):
        hh=H*(.75/nt)*(1.35-.55*k/nt)*(.8+.4*rs.rand()); r=R*(1-.17*k)
        a0=np.linspace(0,2*np.pi,ns+1)+.3
        for j in range(ns): p=[(r*np.cos(a0[j]),y,r*np.sin(a0[j])),(r*np.cos(a0[j]),y+hh,r*np.sin(a0[j])),(r*np.cos(a0[j+1]),y+hh,r*np.sin(a0[j+1])),(r*np.cos(a0[j+1]),y,r*np.sin(a0[j+1]))]; quad(mw,p,wc*(1-.05*k),1.)
        V,I=lathe(np.array([r*.98,r*1.22,r*1.24,r*1.0]),np.array([y+hh*.94,y+hh*.985,y+hh*1.01,y+hh*1.02]),max(ns,12)); mr.add(V,I,wc*.6,.8,flip=True)
        if rs.rand()<.7: # skirt roof
            V,I=lathe(np.array([r*1.42,r*1.38,r*.92]),np.array([y+hh*1.005,y+hh*1.03,y+hh*1.14]),max(ns,12)); mr.add(V,I,rc,.6,flip=True)
        for j in range(10): a=2*np.pi*j/10; c=(r*1.27*np.cos(a),y+hh*.955,r*1.27*np.sin(a)); V,I=ell((.011*H,.014*H,.011*H),c,8,6); em.add(V,I,WARM,1.)
        lam.append(((0,y+hh*.96,r*1.5),H*.016,WARM*3.5)); y+=hh
        if rs.rand()<.5 and k<nt-1: # turret
            a=rs.rand()*6.28; tr=r*.36; c=np.array([np.cos(a)*r*1.05,0,np.sin(a)*r*1.05]); V,I=lathe(np.array([.05*tr,tr,tr,tr]),np.array([y-hh*.65,y-hh*.5,y-hh*.2,y+hh*.1]),14); mw.add(V+c,I,wc,1.,flip=True); V,I=lathe(np.array([tr*1.3,tr*.5,.01]),np.array([y+hh*.09,y+hh*.35,y+hh*.6]),14); mr.add(V+c,I,rc,.5,flip=True)
    r=R*(1-.17*nt); kind=rs.randint(3); s=np.linspace(0,1,20); hr=H*.25
    if kind==0: rr=r*1.35*(1-s)**1.15+.001*H; yy=y+hr*s
    elif kind==1: rr=r*1.3*np.where(s<.5,np.sqrt(np.maximum(1-(2*s-.45)**2*.9,0)),0)+0; rr=r*1.25*np.interp(s,[0,.12,.3,.5,.68,.85,1],[.9,1.12,1.2,.95,.5,.16,.02]); yy=y+hr*.9*s
    else: rr=r*1.2*np.cos(s*np.pi/2)**.8+.002*H; yy=y+r*1.3*np.sin(s*np.pi/2)
    V,I=lathe(rr,yy,28); mr.add(V,I,rc,.42,flip=True); top=yy[-1]; mr.add(*tube([(0,top-.01*H,0),(0,top+.08*H,0)],[.004*H,.0015*H],6),(.3,.2,.08),.3); V,I=ell((.012*H,)*3,(0,top+.085*H,0),10,8); em.add(V,I,WARM,1.); lam.append(((0,top+.085*H,0),.016*H,WARM*3))
    return Asset([part(mw,7,0,.10,max(2.2,H*.035)),part(mr,0,1,1,.6),part(em,4,1,1,5.,2)],H*1.05,R*1.2,lam)
def lamppost(seed=0,H=3.2):
    m=M(); em=M(); m.add(*tube([(0,0,0),(0,H*.9,0),(.12,H*.99,0),(.45,H*1.02,0),(.6,H*.96,0)],[.07,.045,.04,.03,.02],8),(.02,.02,.022),.4); bx(m,(.34,.4,.34),(0,.2,0),(.12,.12,.12),.9); c=(.6,H*.80,0); V,I=ell((.17,.24,.17),c,18,14); em.add(V,I,WARM,1.); V,I=lathe(np.array([.22,.16,.02]),np.array([H*.80+.2,H*.80+.28,H*.80+.40]),12); m.add(V+[.6,0,0],I,(.03,.03,.03),.4,flip=True); return Asset([part(m,0,0,1,1),part(em,4,1,1,7.,2)],H,.5,[(c,.22,WARM*14)])
def tree(seed,H=10.,kind=0):
    """real branching, leaves as folded cards"""
    rs=np.random.RandomState(seed); mb=M(); ml=M(); tips=[]
    def br(p,d,L,r,lev):
        n=6; pts=[p]; dd=d.copy()
        for k in range(n): dd=dd+rs.randn(3)*.13+np.array([0,.05 if lev else .02,0]); dd/=np.linalg.norm(dd); pts.append(pts[-1]+dd*L/n)
        pts=np.array(pts); mb.add(*tube(pts,np.linspace(r,r*.55,n+1),max(4,9-2*lev)),(.085,.060,.045),.9)
        if lev>=3: tips.extend([(q,dd) for q in pts[1:]]); return
        nb=[5,4,4][lev]
        for k in range(nb): t=.45+.55*(k+1)/nb if lev==0 else .3+.7*(k+1)/nb; q=pts[min(n,int(t*n))]; a=k*2.4+rs.rand(); s=np.cross(dd,[np.cos(a),.2,np.sin(a)]); s/=np.linalg.norm(s); nd=dd*.55+s*(.85-.1*lev); nd/=np.linalg.norm(nd); br(q,nd,L*(.62+.15*rs.rand()),r*.52,lev+1)
    br(np.zeros(3),np.array([rs.randn()*.08,1,rs.randn()*.08]),H*.42,H*.030,0); col=np.array([(.035,.085,.022),(.05,.075,.018),(.028,.075,.045)][kind%3])
    T=np.array([t[0] for t in tips]); n=len(T); 
    for k in range(n):
        for j in range(7):
            p=T[k]+rs.randn(3)*H*.022; L=H*(.020+.016*rs.rand()); a=rs.rand()*6.28; e=rs.randn()*.6; V=np.array([[0,0,0],[L*.5,L*.12,-L*.30],[L,0,0],[L*.5,L*.12,L*.30]])@rotZ(e).T@rotY(a).T+p; ml.add(V,[[0,1,2],[0,2,3]],col*(.7+.8*rs.rand()),0)
    return Asset([part(mb,0,0,1,1),part(ml,2,0,0,.5)],H*1.1,H*.45)
def conifer(seed,H=12.):
    rs=np.random.RandomState(seed); mb=M(); ml=M(); mb.add(*tube([(0,0,0),(0,H,0)],[H*.018,H*.003],6),(.07,.05,.04),.9); n=15
    for k in range(n):
        y=H*(.10+.88*k/n); r=H*.21*(1-k/n)**.85+.02*H; nb=9
        for j in range(nb):
            a=j*2*np.pi/nb+k*.7+rs.randn()*.15; l=r*(.8+.4*rs.rand()); w=l*.28; q=np.linspace(0,1,4); V=np.concatenate([np.stack([l*q,-.35*l*q**1.3-.05*l*(1-q),-w*np.sin(np.pi*q**.7)*.9],1),np.stack([l*q,-.28*l*q**1.3,0*q],1),np.stack([l*q,-.35*l*q**1.3-.05*l*(1-q),w*np.sin(np.pi*q**.7)*.9],1)])@rotY(a).T+[0,y,0]; ml.add(V,gridI(3,4),np.array([.016,.045,.028])*(.7+.7*rs.rand()),0)
    return Asset([part(mb,0,0,1,1),part(ml,2,0,0,.7)],H,H*.22)
def folk(seed):
    """cloaked watcher with a lantern, 1.2 m, +x forward"""
    rs=np.random.RandomState(seed); m=M(); em=M(); cc=np.array([(.10,.03,.025),(.03,.05,.10),(.08,.07,.03),(.04,.08,.06),(.10,.05,.08)][seed%5]); s=np.linspace(0,1,16); V,I=lathe(np.interp(s,[0,.1,.5,.8,1],[.34,.32,.23,.15,.07]),s*.92,24,.05,seed); V[:,0]+=.03*np.sin(V[:,1]*3); V*=(1+.04*np.sin(np.arctan2(V[:,2],V[:,0])*8)*(1-V[:,1:2].T[0]))[:,None]*[1,0,1]+np.array([0,1,0]); m.add(V,I,cc,.9,flip=True)
    def hf(V,D): V=V.copy(); b=ssn(.2,-.9,D[:,0]); V[:,0]-=.06*b; V[:,1]+=.05*b; return V
    V,I=ell((.15,.17,.145),(.01,1.02,0),24,18,hf); m.add(V,I,cc*1.15,.9); V,I=ell((.085,.11,.095),(.085,1.0,0),16,12); m.add(V,I,(.30,.20,.14),.7)
    for sz in (1,-1): V,I=ell((.012,.018,.012),(.165,1.015,sz*.036),8,6); m.add(V,I,(.01,.01,.01),.1)
    m.add(*tube([(.05,.80,.18),(.24,.84,.22),(.38,1.02,.20)],[.07,.055,.035],8),cc,.9); m.add(*tube([(.38,1.02,.20),(.40,1.22,.20),(.46,1.24,.20)],[.010,.010,.008],5),(.06,.04,.02),.6); c=(.46,1.10,.20); V,I=ell((.065,.085,.065),c,14,10); em.add(V,I,WARM,1.); return Asset([part(m,0,0,1,1),part(em,4,1,1,9.,2)],1.25,.4,[(c,.08,WARM*16)])
def jelly():
    """sky medusa, unit bell radius. two parts: bell, skirts/tentacles"""
    b=M(); s=np.linspace(0,1,60); rr=np.sin(s*np.pi*.56)**.9*1.0; yy=.72*np.cos(s*np.pi*.56); V,I=lathe(rr,yy,128); a=np.arctan2(V[:,2],V[:,0]); q=np.repeat(s,128); V[:,1]+=-.05*q**6*np.abs(np.sin(a*8)); V[:,[0,2]]*=(1+.03*q**3*np.cos(a*16))[:,None]; rib=np.exp(-((np.abs(np.sin(a*8)))/.10)**2)*ssn(.12,.35,q); rim=ssn(.90,1.,q); gl=.16+.30*rib+.55*rim+.45*np.exp(-(q/.16)**2); b.add(V,I,np.array([.30,.42,.60]),gl,flip=True); V2=V*[.93,.86,.93]; b.add(V2,I,[.45,.30,.60],.10+.25*np.exp(-((q-.35)/.12)**2)*(np.cos(a*4)**2))
    tn=M(); rs=np.random.RandomState(4)
    for k in range(44):
        a=2*np.pi*k/44+rs.randn()*.03; L=1.2+3.4*rs.rand()**1.5; t=np.linspace(0,1,60); ph=rs.rand()*6.28; cu=.35*rs.randn(); r=.97*(1-(.45+.25*rs.rand())*t**.8)+.13*np.sin(t*(5+4*rs.rand())+ph)*t; aa=a+cu*t*t+.30*np.sin(t*(4+4*rs.rand())+ph)*t; P=np.stack([r*np.cos(aa),-.14-L*t,r*np.sin(aa)],1); bead=.6+.4*np.sin(t*70)**2; tn.add(*tube(P,.0075*(1-.75*t)*bead+.0012,5),[.4,.5,.7],.35+.5*(1-t))
    for k in range(6): # frilled oral arms
        a=2*np.pi*k/6; t=np.linspace(0,1,90); w=np.linspace(-1,1,7); L=1.9+.5*rs.rand(); ph=rs.rand()*6; T,Wd=np.meshgrid(t,w,indexing='ij'); rad=.14+.10*np.sin(T*6+ph)*T; wid=.16*np.sin(np.pi*T**.6*.97+.05); ru=.06*np.sin(T*46+Wd*3+ph)*np.abs(Wd); V=np.stack([(rad+ru)*np.cos(a)-wid*Wd*np.sin(a),.25-L*T,(rad+ru)*np.sin(a)+wid*Wd*np.cos(a)],-1).reshape(-1,3); tn.add(V,gridI(90,7),[.5,.4,.65],.25+.35*np.abs(Wd.ravel()))
    return Asset([part(b,9,2,.55,1,4),part(tn,9,2,.7,1,4)],4,1.,[((0,-.2,0),.5,np.array([.35,.45,1.])*.5)])
def bird(ph):
    m=M(); w=np.sin(ph); V=np.array([[.5,0,0],[-.1,.03,.05],[-.6,0,0],[-.1,.03,-.05]]); m.add(V,[[0,1,2],[0,2,3]],(.35,.36,.40),.8)
    for s in (1,-1): V=np.array([[.18,0,0],[-.18,0,0],[.12,.30*w,s*.45],[-.16,.28*w,s*.45],[-.10,.42*w-.12*abs(w),s*.98]]); m.add(V,[[0,2,1],[1,2,3],[2,4,3]],(.40,.42,.46),.8)
    V,I,N,C=m.out(); return rt.mesh(V,I,N,C,2,0,0,.6)
def paperlantern():
    m=M(); s=np.linspace(0,1,26); V,I=lathe(PCH([0,.2,.7,.92,1],[.24,.30,.36,.22,.01])(s),s*.95,28); m.add(V,I,np.array([1.,.40,.09])*(1.25-.85*np.repeat(s,28))[:,None],1.,flip=True); V,I,N,C=m.out(); return rt.mesh(V,I,N,C,4,1,1,2.2)
def flower(seed,op):
    """day-flower: op 0 closed bud .. 1 open. height 1"""
    rs=np.random.RandomState(seed); st=M(); pe=M(); t=np.linspace(0,1,14); b=rs.randn(2)*.10; P=np.stack([b[0]*t*t,t*.86,b[1]*t*t],1); st.add(*tube(P,.014*(1.2-.3*t),8),(.05,.10,.025),.5); tp=P[-1]
    for k in range(3): V,I=leaf(.38,.055,.5,.25,8,.5); st.add(V@rotZ(.5).T@rotY(k*2.2+rs.rand()).T+P[2+2*k],I,(.045,.10,.025),.5)
    V,I=ell((.055,.04,.055),tp+[0,.02,0],20,14); st.add(V,I,(.55,.28,.02),.7)
    for ring,(n,L,w) in enumerate(((9,.30,.062),(8,.26,.058))):
        for k in range(n):
            a=2*np.pi*(k+.5*ring)/n+.1; el=1.42-op*(1.12-.22*ring)+rs.randn()*.05; q=np.linspace(0,1,12); cur=(1-op)*.9-.35*op; th=el+cur*q; x=np.cumsum(np.cos(th))*L/12; y=np.cumsum(np.sin(th))*L/12; ww=w*np.sin(np.pi*(q*.94+.03)**.8)**.75; cp=.5*(1-op)+.15; V=np.concatenate([np.stack([x,y,0*x],1)+np.stack([-cp*ww*s_*s_*np.sin(th),cp*ww*s_*s_*np.cos(th),ww*s_],1) for s_ in (-1,-.5,0,.5,1)]); col=np.array([.85,.42,.10])*(1-q)[:,None]+np.array([.92,.80,.62])*q[:,None] if seed%2==0 else np.array([.55,.10,.25])*(1-q)[:,None]+np.array([.80,.35,.55])*q[:,None]; pe.add(V@rotY(a).T+tp+[.02*np.cos(a),.0,-.02*np.sin(a)],gridI(5,12),np.tile(col,(5,1)),0)
    V,I,N,C=st.out(); g0=rt.mesh(V,I,N,C,6,0,1,20.); V,I,N,C=pe.out(); g1=rt.mesh(V,I,N,C,2,0,0,.5); return g0,g1
def ladder(seed,hm):
    """pilgrim stair and lamps on a giant's side faces, in domino units"""
    m=M(); em=M(); rs=np.random.RandomState(seed); lam=[]; st=float(np.clip(1.0/hm,.0016,.012))
    for s in (1,-1):
        y=.02; d=1
        while y<.95:
            L=.125; n=14; ys=y+np.linspace(0,.05,n)
            for k in range(n): x=-.08+d*(-L/2+L*k/(n-1)); V,I,N=box((L/n*1.1,st,st*2.2),(x,ys[k],s*(.25+st))); m.add(V,I,(.22,.20,.18),.9,N=N)
            V,I=ell((max(st*.35,.0011),)*3,(-.08+d*L/2,y+.05+st*2.5,s*(.25+st*1.6)),8,6); em.add(V,I,WARM,1.); y+=.05; d=-d
    return m,em
