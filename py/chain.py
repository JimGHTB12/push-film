"""Domino chain: geometry in metres (double), analytic contact kinematics."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
H0=.012; RS=1.5; N=38; TH=.16; W=.5; GAP=.55
D=GAP+TH*RS                      # pivot-to-pivot in units of h_i
KAP=np.radians(-2.1)              # spiral turn per domino
h=H0*RS**np.arange(N+1); HW=2.2  # wall ratio
h[N]=h[N-1]*HW
LNS=np.log(RS)
# similarity: p_i = C h_i e^{i kap i} (complex, x+iz). |RS e^{ik}-1| C = D
C=D/abs(RS*np.exp(1j*KAP)-1)
DELTA=np.angle(RS*np.exp(1j*KAP)-1)
def pos(u): return C*H0*np.exp((LNS+1j*KAP)*np.asarray(u,float))
def hdg(u): return KAP*np.asarray(u,float)+DELTA     # heading angle (travel direction) at u
p=pos(np.arange(N+1)); yaw=hdg(np.arange(N+1))
p[N]=p[N-1]+h[N-1]*(GAP+TH*HW)*np.exp(1j*yaw[N-1]); yaw[N]=yaw[N-1]
# ---- timing
T_PUSH=10.2                      # first domino passes balance
T0,T1=.50,4.7
r=(T1/T0)**(1/(N-1)); dT=T0*r**np.arange(N)   # time from start of fall i to impact on i+1
# free fall shape theta(s), s in 0..1, theta(1)=asin(GAP)
def shape():
    a=.0; tau=TH; best=None
    from scipy.integrate import solve_ivp
    w0=.42
    f=lambda t,y:[y[1],np.sin(y[0])-.35*tau*np.cos(y[0])+.05]
    s=solve_ivp(f,[0,12],[0,w0],max_step=.005,dense_output=True); th=s.y[0]; k=np.argmax(th>np.arcsin(GAP)); t1=np.interp(np.arcsin(GAP),th[:k+1],s.t[:k+1]); 
    t=np.linspace(0,3.5*t1,2000); return t/t1,np.minimum(s.sol(np.minimum(t,s.t[-1]))[0],np.pi*.5),t1
_s,_th,_t1=shape()
TI=T_PUSH+np.concatenate([[0],np.cumsum(dT)])   # TI[i] = time domino i starts falling (struck); TI[N] = wall struck
T_WALLHIT=TI[N]; T_HOLD=5.2; T_WALLGO=T_WALLHIT+T_HOLD; T_WALLFALL=15.0; PUL0=2.6; PULD=2.6
def tpulse(i): return T_WALLHIT+PUL0+PULD*(np.asarray(i,float)/N)**1.5   # when the light passes domino i the second time
def ipulse(t): return N*np.clip((t-T_WALLHIT-PUL0)/PULD,0,1)**(1/1.5)
def free(i,t): return np.interp((t-TI[i])/dT[i],_s,_th) if t>TI[i] else 0.
def lean(th2,D_,t2):  # angle of a domino (h=1) resting on next whose angle is th2, pivot distance D_, thickness t2
    a=D_*np.cos(th2)-t2
    if a>0: return th2+np.arcsin(min(a,1))
    return np.arctan2(D_-t2*np.cos(th2),t2*np.sin(th2))
WALLMAX=np.radians(90.)
def wall(t):
    if t<T_WALLHIT: return 0.
    x=t-T_WALLHIT; sh=.0022*np.exp(-x*1.3)*np.sin(x*9)*min(1,x*8)
    g=t-T_WALLGO
    if g<=0: return max(sh,0)+.0008*min(1,x/T_HOLD)
    s=min(g/T_WALLFALL,1.); e=.0008+.0012*g+ (np.pi/2-.02)*(.10*s**2+.90*s**3.6); return min(e,WALLMAX)
def wobble0(t):  # the ladybug's pushes, before the fall
    q=0.
    for t0,a in ((6.55,.045),(8.0,.085)):
        x=t-t0
        if 0<x<1.2: q+=a*np.sin(np.pi*min(x/.42,1))*(1 if x<.42 else 0) - (a*.22*np.sin((x-.42)*26)*np.exp(-(x-.42)*7) if x>=.42 else 0)
    x=t-(T_PUSH-.75)
    if 0<x<.75: q+=.16*(x/.75)**2
    return abs(q)
def angles(t):
    a=np.zeros(N+1); a[N]=wall(t)
    last=-1
    for i in range(N):
        if t>TI[i]: last=i
    if last<0: a[0]=wobble0(t); return a
    k=last
    if k<N and t<=TI[min(k+1,N)]: a[k]=free(k,t)
    if k==0: a[0]=max(a[0],.16+.0*t) if t<TI[0]+.2 else a[0]
    for i in range(k if t>TI[k+1] else k-1,-1,-1):
        ratio=h[i+1]/h[i]; D_=GAP+TH*ratio
        a[i]=lean(a[i+1],D_,TH*ratio)
    if t>TI[0]: a[0]=max(a[0],.16*np.exp(-(t-TI[0])*2))
    return a
NP=[1,2,3,5,4,6,2,3,1,4,6,5,3,2,4,1,5,6,3,4,2,6,5,1,3,6,4,2,5,3,1,6,2,4,5,6,3,5,6]
if __name__=='__main__':
    print('C',C,'elev',np.degrees(np.arctan(1/C)),'contact',np.degrees(np.arcsin(GAP))); print('h',h[[0,5,10,15,20,25,30,35,37,38]]); print('TI',TI.round(2)); print('wallgo',T_WALLGO,'down',T_WALLGO+T_WALLFALL)
    for t in (TI[5]-.01,TI[5],TI[5]+.1,TI[5]+.4,TI[6]+.1): print(round(t,2),np.degrees(angles(t)[:8]).round(1))
