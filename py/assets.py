import numpy as np, rt
from geo import *
class Asset:
    def __init__(s,parts,H,R,lamps=()): s.parts=parts; s.H=H; s.R=R; s.lamps=lamps
def part(m,mat,flags=0,scale=1.,p0=1.,mask=255): V,I,N,C=m.out(); return (rt.mesh(V,I,N,C,mat,flags,scale,p0),mask)
# mask bits: 1 = blocks light, 2 = lamp geometry (camera sees, shadows ignore)
def moss(seed):
    rs=np.random.RandomState(seed); m=M(); bend=rs.randn(2)*.18; n=34; H=1.
    t=np.linspace(0,1,7); P=np.stack([bend[0]*t**2,H*t,bend[1]*t**2],1); m.add(*tube(P,.022*(1-.6*t),5),[.06,.05,.015],0)
    for k in range(n):
        tt=(k+.5)/n; p=np.array([np.interp(tt,t,P[:,j]) for j in range(3)]); L=.34*(1-.45*tt)*(.8+.4*rs.rand()); V,I=leaf(L,L*.17,bend=.55+.5*tt,fold=.35,n=5,shape=.6); el=.25+.75*tt; V=V@rotZ(el).T@rotY(k*2.39996+rs.rand()*.3).T+p; c=np.array([.055,.115,.016])*(1-tt)+np.array([.17,.30,.035])*tt; m.add(V,I,c*(.8+.4*rs.rand()),0)
    return Asset([part(m,2,0,0,.42)],1,.35)
def spore(seed):
    rs=np.random.RandomState(seed); m=M(); t=np.linspace(0,1,14); b=rs.randn(2)*.15; P=np.stack([b[0]*t**2+.10*ssn(.8,1,t),t-.06*ssn(.85,1,t)**2,b[1]*t**2],1); m.add(*tube(P,.008,6),[.30,.07,.02],.35); V,I=ell((.03,.085,.03),(0,0,0),12,10); V=V@rotZ(-.9).T+P[-1]+[.05,-.03,0]; m.add(V,I,[.30,.16,.03],.3); return Asset([part(m,6,0,1,30.)],1,.1)
def ssn(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def pebble(seed,col=(.20,.19,.18)):
    rs=np.random.RandomState(seed); V,I=ell((1,.62+.2*rs.rand(),.7+.3*rs.rand()),(0,0,0),48,32); V=V*(1+.16*vn(V,.35,seed,4))[:,None]; N=None; m=M(); c=np.array(col)*(.75+.5*rs.rand())*(1+.25*vn(V,1.2,seed+9,3))[:,None]; m.add(V,I,np.clip(c,0.01,1),.55+.3*rs.rand()); return Asset([part(m,0,3,1,5.)],.8,1.)
def shroom(seed,kind=0):
    """glowing fungus, height 1. alpha = glow"""
    rs=np.random.RandomState(seed); m=M(); b=rs.randn(2)*.16; t=np.linspace(0,1,22); cr=[.42,.30,.52,.24][kind]; ch_=[.26,.42,.16,.34][kind]; y1=1-ch_*.55
    P=np.stack([b[0]*t**2,y1*t,b[1]*t**2],1); r=.050*(1.35-.6*t+.5*np.exp(-t*9)); m.add(*tube(P,r,18),[.42,.40,.42],.30*t**3+.05)
    top=P[-1]; s=np.linspace(0,1,26); rr=cr*np.sin(s*np.pi/2)**.85; yy=ch_*np.cos(s*np.pi/2)**(.8 if kind!=1 else 1.1)
    V,I=lathe(rr,yy,56,.03,seed); V[:,1]+=.018*np.sin(np.arctan2(V[:,2],V[:,0])*9+seed)*(np.hypot(V[:,0],V[:,2])/cr)**3*cr*2; RT=rotZ(rs.randn()*.10); V=V@RT.T; gl=.02+.35*s**4; m.add(V+top,I,np.array([[.16,.15,.26]])*(1-s)[:,None]+np.array([[.34,.44,.50]])*s[:,None],gl,flip=True)
    # gills: radial fins under the cap
    ng=44
    for k in range(ng):
        a=2*np.pi*k/ng; q=np.linspace(.14,.94,9); rx=cr*q; yt=np.interp(rx,rr,yy)-.045; dp=(.075*np.sin(np.pi*q**.8)+.004)*[1,1.2,.8,1][kind]; V=np.concatenate([np.stack([rx*np.cos(a),yt,rx*np.sin(a)],1),np.stack([rx*np.cos(a),yt-dp,rx*np.sin(a)],1)])@RT.T; m.add(V+top,gridI(2,9),[.35,.5,.55],np.concatenate([np.full(9,1.),np.full(9,.75)]))
    V,I=lathe(np.array([.02,cr*.5,cr*.97]),np.interp([.02,cr*.5,cr*.97],rr,yy)-.030,40); V=V@RT.T; m.add(V+top,I,[.3,.5,.55],1.); 
    gc=np.array([.12,.75,1.0]); return Asset([part(m,9,0,1.5,1.)],1,cr,[((top[0],y1-.10,top[2]),cr*.45,gc*.42)])
def dew(): V,I=ell((1,.93,1),(0,.75,0),40,28); m=M(); m.add(V,I,[1,1,1]); return Asset([part(m,8,0,1,1.33,255-1)],1.6,1.)
def grass(seed,n=9,H=1.):
    rs=np.random.RandomState(seed); m=M()
    for k in range(n):
        L=H*(.55+.5*rs.rand()); a=rs.rand()*6.28; q=np.linspace(0,1,9); lean=.12+.5*rs.rand()**2; droop=1.1*rs.rand(); x=L*(lean*q+droop*.28*q**3); y=L*(q-.22*droop*q**3); w=.016*H*(1-q**2.2)*(.7+.6*rs.rand())+.0003; V=np.concatenate([np.stack([x,y,-w],1),np.stack([x-.35*w,y,0*w],1),np.stack([x,y,w],1)]); V=V@rotY(a).T+[rs.randn()*.05*H,0,rs.randn()*.05*H]; c=np.array([[.035,.065,.012]])*(1-q)[:,None]+np.array([[.11,.20,.035]])*q[:,None]; m.add(V,gridI(3,9),np.tile(c*(.7+.6*rs.rand()),(3,1)),0)
    return Asset([part(m,2,0,0,.40)],1,.4)
def clover(seed):
    rs=np.random.RandomState(seed); m=M(); st=M()
    for k in range(5):
        a=rs.rand()*6.28; L=.6+.4*rs.rand(); d=.16*rs.rand()+.03; t=np.linspace(0,1,8); P=np.stack([(d+.12*t*t)*np.cos(a)*t,L*t,(d+.12*t*t)*np.sin(a)*t],1); st.add(*tube(P,.010,6),[.08,.13,.03],.5); tp=P[-1]; nl=3 if rs.rand()<.93 else 4
        for j in range(nl):
            q=np.linspace(0,1,8); w=.15*np.sin(np.pi*q**.75*.92)**.8; w[-1]=.035; x=.23*q; V=np.concatenate([np.stack([x-.02*(q>.95),.05*q+.45*w-.06*q*q,-w],1),np.stack([x-.05*(q>.95),.05*q-.06*q*q,0*w],1),np.stack([x-.02*(q>.95),.05*q+.45*w-.06*q*q,w],1)]); V=V@rotY(a+j*2*np.pi/nl+.3).T+tp; mk=np.exp(-((np.tile(q,3)-.55)/.10)**2)[:,None]; c=np.array([.045,.13,.025])*(1-.55*mk)+np.array([.22,.32,.16])*.55*mk; m.add(V,gridI(3,8),c,0)
    return Asset([part(m,2,0,0,.45),part(st,6,0,1,20.)],1,.5)
def fern(seed):
    rs=np.random.RandomState(seed); m=M()
    for k in range(9):
        a=2*np.pi*k/9+rs.rand()*.4; L=.85+.35*rs.rand(); t=np.linspace(0,1,30); th=1.25-1.7*t**1.4*(.7+.4*rs.rand()); dx=np.cos(th)*L/30; dy=np.sin(th)*L/30; x=np.cumsum(dx); y=np.cumsum(dy); P=np.stack([x,y,0*x],1); V,I=tube(P,.008*(1-.85*t),5); R=rotY(a); m.add(V@R.T,I,[.06,.08,.02],0)
        for j in range(2,30):
            for s in (1,-1):
                q=t[j]; l=.26*np.sin(np.pi*(q*.93+.05)**.75)**1.1*L+.01; n=7 if l>.12 else 4; 
                Vl,Il=leaf(l,l*.13,bend=-.25,fold=.2,n=6,shape=.5); Vl=Vl@rotY(-s*(1.35-.35*q)).T@rotZ(th[j]*.55).T+P[j]; m.add(Vl@R.T,Il,np.array([.04,.10,.02])*(.8+.5*rs.rand())*(1+.8*q),0)
    return Asset([part(m,2,0,0,.45)],1.,1.1)
