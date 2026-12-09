# the whole soundtrack, synthesised on the film's clock. every event time comes from the same chain/camera code the picture uses
import numpy as np, scipy.signal as ss_, scipy.io.wavfile as wf, math
import clock, chain as ch, cam, world
SR=48000; N=int(round(clock.NF/clock.FPS*SR)); T=lambda t:float(clock.film(t)); R=np.random.RandomState(12)
tt=np.arange(N)/SR
B={k:np.zeros((N+SR*12,2)) for k in ('fx','mus','amb','s','m','l','mm','ml')}   # dry buses, then reverb sends (small/mid/vast, music mid/vast)
Z=lambda x:T(x+2.23) if 8<=x<80 else float(x)   # cue seconds written against the first cut -> current clock
kz=lambda k:Z(k) if isinstance(k,int) else k
hz=lambda m:440*2**((m-69)/12)
def env(n,a,d,s=0.): t=np.arange(n)/SR; return np.minimum(1,t/max(a,1e-4))*np.exp(-np.maximum(t-a,0)/d)
def put(b,t,x,g=1.,pan=0.):
    i=int(round(t*SR)); 
    if x.ndim==1: x=x[:,None]*np.array([math.cos((pan+1)*math.pi/4),math.sin((pan+1)*math.pi/4)])*1.2
    if i<0: x=x[-i:]; i=0
    n=min(len(x),len(B[b])-i)
    if n>0: B[b][i:i+n]+=x[:n]*g
def noise(n,st=False): return R.randn(n,2) if st else R.randn(n)
def bp(x,lo,hi,o=2):
    lo=max(lo,8.); hi=min(hi,SR*.47); s=ss_.butter(o,[lo,hi],'band',fs=SR,output='sos'); return ss_.sosfilt(s,x,axis=0)
def lp(x,f,o=2): return ss_.sosfilt(ss_.butter(o,min(f,SR*.47),'low',fs=SR,output='sos'),x,axis=0)
def hp(x,f,o=2): return ss_.sosfilt(ss_.butter(o,f,'high',fs=SR,output='sos'),x,axis=0)
def modal(f,rat,amp,dec,n):
    t=np.arange(n)/SR; y=np.zeros(n)
    for r,a,d in zip(rat,amp,dec):
        if f*r<17000: y+=a*np.exp(-t/d)*np.sin(2*np.pi*f*r*t+R.rand()*.6)
    return y*np.minimum(1,t/.0008)
def drop(f0,f1,tc,dec,n): t=np.arange(n)/SR; f=f1+(f0-f1)*np.exp(-t/tc); return np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t/dec)*np.minimum(1,t/.002)
def sweepn(n,fc,bw,st=True):
    """noise through a moving one-pole pair (state-variable), fc array"""
    from numba import njit
    x=noise(n,st) if st else noise(n)[:,None]; return _svf(x,np.clip(fc,20,SR*.16),bw)
from numba import njit
@njit(cache=True)
def _svf(x,fc,q):
    y=np.zeros_like(x)
    for c in range(x.shape[1]):
        lo=0.;ba=0.
        for i in range(x.shape[0]):
            f=2*math.sin(math.pi*fc[i]/48000.); lo+=f*ba; h=x[i,c]-lo-q*ba; ba+=f*h; y[i,c]=ba
    return y
def saws(f,n,bright,det=.006,voices=5,vib=.0,seed=0,st=True):
    """additive detuned saw stack, stereo. bright: cutoff (Hz) array or scalar"""
    r=np.random.RandomState(seed+int(f*7)); t=np.arange(n)/SR; y=np.zeros((n,2)); m=256; tb=np.arange(0,n+m,m); br=np.broadcast_to(bright,(n,))[np.minimum(tb,n-1)]; K=int(min(40,9000/f)) or 1
    for v in range(voices):
        d=(v-(voices-1)/2)/max(voices-1,1)*2*det; w=1+d; ph=2*np.pi*f*w*t+vib*np.sin(2*np.pi*(4.7+.5*r.rand())*t+r.rand()*6)*f/5. +.35*np.sin(2*np.pi*(.11+.2*r.rand())*t+r.rand()*6); p0=r.rand()*6.28; s=np.zeros(n)
        for k in range(1,K+1):
            g=1/k/(1+(k*f/np.maximum(br,30.))**4)**.5
            if g.max()<2e-4: break
            s+=np.interp(np.arange(n),tb,g)*np.sin(k*(ph+p0))
        pn=.5+.42*(v-(voices-1)/2)/max((voices-1)/2,1)*(1 if v%2 else -1); y+=s[:,None]*np.array([math.cos(pn*math.pi/2),math.sin(pn*math.pi/2)])
    return y/voices**.5
def chord(b,t0,t1,notes,g,bright,a=1.,r=1.5,vib=0.,seed=0,send=None,sg=.6,sw=None,det=.006,voices=5):
    n=int((t1-t0+r)*SR); t=np.arange(n)/SR; e=np.minimum(1,t/a)**1.5*np.clip((t1-t0+r-t)/r,0,1)**1.5
    if sw is not None: e=e*np.interp(t,*sw)
    br=np.interp(t,*bright) if isinstance(bright,tuple) else bright; y=sum(saws(hz(m),n,br,det,voices,vib,seed+k)*(.9 if m<45 else .62 if m<60 else .45) for k,m in enumerate(notes)); y=y*e[:,None]/len(notes)**.5
    put(b,t0,y,g)
    if send: put(send,t0,y,g*sg)
def bell(f,dec,n=None,k=1.): n=n or int(dec*5*SR); return modal(f,[.5,1,1.19,1.5,2,2.74,3.76,5.2],[.35,1,.5,.35,.5,.3,.2,.1],[dec*1.6,dec,dec*.8,dec*.6,dec*.55,dec*.35,dec*.22,dec*.15],n)*k
def cel(m,dec=.9): f=hz(m); return modal(f,[1,2.0,4.0,6.7],[1,.12,.28,.07],[dec,dec*.5,dec*.28,dec*.1],int(dec*5*SR))
# ------------------------------------------------------------------ harmony: one chord per stretch of the chain
PC=dict(D=2,E=4,F=5,G=7,A=9,Bb=10,C=0,Fs=6,B=11,Cs=1)
BL=[(1,'D F A C E'),(6,'Bb D F A C'),(11,'F A C G'),(15,'C E G D'),(19,'D F A E'),(22,'Bb D F C'),(25,'G Bb D A'),(27,'F A C G'),(29,'D F A E'),(30,'Bb D F A'),(31,'F A C E'),(32,'C E G D'),(33,'G Bb D F'),(34,'D F A E'),(35,'Bb D F C'),(36,'C E G Bb'),(37,'A D E G'),(38,'D A')]
def block(i): return [b for b in BL if b[0]<=max(i,1)][-1]
def near(m,names): c=[k for k in range(12,110) if k%12 in [PC[x] for x in names]]; return min(c,key=lambda k:abs(k-m))
MID=[near(99-1.85*i,block(i)[1].split()) for i in range(39)]
for i in range(1,39):
    if MID[i]==MID[i-1]: c=[k for k in range(12,MID[i]) if k%12 in [PC[x] for x in block(i)[1].split()]]; MID[i]=c[-1]
SI=[T(x) for x in ch.TI]; DT=[SI[i+1]-SI[i] for i in range(38)]+[4.]
# ------------------------------------------------------------------ strikes
def strike(i,t,g=1.,soft=False):
    f=hz(MID[i]); st=0 if i<7 else 1 if i<14 else 2 if i<20 else 3 if i<27 else 4; s=i/37.; pan=-.25+.1*math.sin(i*2.1)
    if st==0: n=int(1.6*SR); y=modal(f,[1,2.71,5.15],[.7,.35,.2],[.10,.05,.02],n)+.30*cel(MID[i],.55)[:n].copy() if False else None
    if st==0:
        n=int(2.*SR); y=modal(f,[1,2.71,5.15],[.6,.4,.25],[.09,.045,.018],n); c=cel(MID[i],.45); m=min(n,len(c)); y[:m]+=.45*c[:m]; k=int(.012*SR); y[:k]+=hp(noise(k),2500)*env(k,.0003,.003)*.5; y+=drop(420,210,.01,.03,n)*.35; put('fx',t,y,.17*g,pan); put('s',t,y,.10*g,pan)
    elif st==1:
        n=int(2.4*SR); y=modal(f,[1,3.93,9.6],[.9,.28,.12],[.32,.08,.025],n)+.35*modal(f/2,[1,2.4],[1,.5],[.07,.03],n); k=int(.02*SR); y[:k]+=bp(noise(k),900,6000)*env(k,.0003,.005)*.7; y+=drop(240,105,.012,.06,n)*.6; put('fx',t,y,.21*g,pan); put('m',t,y,.09*g,pan)
    elif st==2:
        n=int(4*SR); y=modal(f,[1,2.0,3.02,4.23,6.3],[.8,.4,.3,.2,.1],[.8,.4,.25,.15,.07],n)+drop(170,62,.02,.16,n)*1.0; k=int(.12*SR); y[:k]+=bp(noise(k),300,5000)*env(k,.0005,.028)*.65; put('fx',t,y,.25*g,pan); put('m',t,y,.15*g,pan); put('l',t,y,.06*g,pan)
    else:
        big=(i-20)/18.; n=int((5+5*big)*SR); sc=float(np.clip(DT[i]/(1.6+.9*big),.50,1.)); y=modal(f,[1,1.5,2.0,2.99,4.1],[.9,.25,.5,.25,.12],[(.9+1.5*big)*sc,(.6+big)*sc,(.6+big)*sc,.4*sc,.2],n)*(.75-.2*big)+drop(150-40*big,46-13*big,.035+.04*big,(.35+.8*big)*sc,n)*1.25
        k=n; cr=bp(noise(k,True),180,4200)*env(k,.0006,.05+.07*big)[:,None]*(1.0+.3*big)+bp(noise(k,True),1200,8500)*env(k,.0004,.016)[:,None]*(1.5+.6*big); bo=lp(noise(k,True),190-60*big,2)*env(k,.004,(.5+1.3*big)*sc)[:,None]*(1.15+.8*big)+bp(noise(k,True),110,620)*env(k,.003,(.22+.45*big)*sc)[:,None]*(.8+.5*big); y=y[:,None]*np.array([1.,.96])+cr+bo
        y=np.tanh(y*.9)/.9; put('fx',t,y,(.28+.13*big)*g); put('l',t,y,(.10+.08*big)*g); put('m',t,y,.10*g)
    if i>=13 and not soft:   # debris: grains raining after the blow
        big=(i-13)/25.; D=DT[min(i,37)]*(.8+1.2*big); ng=int((40+340*big)*min(1.,.25+DT[min(i,37)]/2.4)); y=np.zeros((int((D+1.)*SR),2))
        for q in range(ng):
            a=.05*D+D*R.rand()**1.7; fg=(2600-1900*big)*(.4+1.5*R.rand()); m=int(.05*SR); z=modal(fg,[1,1.73],[1,.5],[.006+.012*R.rand(),.004],m)*R.rand()**2; p=int(a*SR); pn=R.rand(); y[p:p+m,0]+=z*math.cos(pn*1.57); y[p:p+m,1]+=z*math.sin(pn*1.57)
        put('fx',t,y,(.035+.03*big)*g); put('m',t,y,.03*g)
for i in range(1,38): strike(i,SI[i])
# air pushed by each falling giant: rises into its own blow
for i in range(9,38):
    a,b=SI[i],SI[i+1]; n=int((b-a+.25)*SR); x=np.arange(n)/SR/(b-a); s=(i-9)/28.; w=np.clip(x,0,1)**3.2*np.clip((1.06-x)/.06,0,1); y=sweepn(n,(900-640*s)*(.45+1.1*np.clip(x,0,1)**2),.8)*w[:,None]; put('fx',a,y,.035+.075*s); put('m',a,y,.03)
    if i>=24: y=lp(noise(n,True),75)*(np.clip(x,0,1)**2*np.clip((1.06-x)/.06,0,1))[:,None]; put('fx',a,y,.30*(i-22)/15.)
# ------------------------------------------------------------------ the push
for t,d,g in ((6.55,.5,.5),(8.0,.6,.7),(9.35,.85,1.)):
    n=int(d*SR); x=np.arange(n)/n; rate=np.cumsum((38+75*np.sin(np.pi*x)**.8)*(1+.35*np.cumsum(noise(n))/SR**.5))/SR; imp=np.diff(np.floor(rate),prepend=0)>0; y=ss_.fftconvolve(imp*(.5+R.rand(n)),modal(620,[1,1.83,2.9,4.6],[1,.7,.5,.3],[.010,.008,.005,.003],int(.06*SR)))[:n]*np.sin(np.pi*x)**.7; put('fx',T(t),y,.075*g,.05); put('s',T(t),y,.05*g)
    n=int(.3*SR); put('fx',T(t)-.01,drop(230,120,.02,.04,n)+hp(noise(n),3000)*env(n,.001,.004)*.2,.09*g,.0)   # head meets bone
# first domino rocks back after each failed shove
for t,g in ((7.35,.6),(8.9,.8)): n=int(.5*SR); put('fx',T(t),modal(1250,[1,2.7,5.1],[.6,.35,.2],[.05,.03,.012],n)+drop(330,190,.01,.03,n)*.5,.08*g,.1); put('s',T(t),modal(1250,[1,2.7],[.6,.3],[.05,.03],n),.05*g)
# her feet
pt=np.arange(clock.T0+.01,10.4,.002); ph=np.array([world.bugstate(x)[1]['ph'] for x in pt]); sv=np.array([world.bugstate(x)[1]['stride'] for x in pt]); st_=np.floor(ph*2); 
for k in np.where(np.diff(st_)!=0)[0]:
    if sv[k]>.02:
        for j in range(3): n=int(.03*SR); put('fx',T(pt[k])+.007*j+.004*R.rand(),modal(3400+1500*R.rand(),[1,1.9],[1,.4],[.003,.002],n),.020+.012*R.rand(),-.1)
# ------------------------------------------------------------------ the slab
SH=T(ch.T_WALLHIT); GO=T(ch.T_WALLGO); SUN=T(99.24); DOWN=T(ch.T_WALLGO+ch.T_WALLFALL); DV=T(cam.T_DIVE); HM=T(cam.T_HOME); OFF=T(world.T_OFF); OPN=T(world.T_OPEN); EC=T(cam.T_END-4.6); END=N/SR; PU=T(ch.T_WALLHIT+ch.PUL0); IG=T(ch.T_WALLGO+2.62)
def slam(t,g,long=1.):
    n=int(9*SR); y=(drop(120,27,.09,1.5*long,n)*1.5+drop(62,36,.2,2.1*long,n)*.6)[:,None]*np.ones(2)+lp(noise(n,True),150)*env(n,.003,1.3*long)[:,None]*3.4+bp(noise(n,True),150,3600)*env(n,.0006,.16)[:,None]*1.5+bp(noise(n,True),1200,9000)*env(n,.0004,.020)[:,None]*2.6+bp(noise(n,True),60,420)*env(n,.004,.6*long)[:,None]*1.2; y+=modal(hz(26),[1,2,3.01,4.3,5.9,8.2],[.5,.6,.5,.35,.2,.12],[2.2,1.8,1.4,.9,.5,.3],n)[:,None]*.9; y=np.tanh(y*.85)/.85; put('fx',t,y,.46*g); return y
y=slam(SH,1.0,.62); put('m',SH,y,.12)                                   # struck: huge, then nothing gives
y=slam(DOWN,1.12,1.25); put('l',DOWN,y,.16); put('m',DOWN,y,.10)
# the push runs the whole chain again as light
for i in range(0,38): t=T(float(ch.tpulse(i))); c=cel(MID[i]+12 if i>24 else MID[i],.55+.6*i/38); put('mus',t,c,.11+.07*i/38,-.6+1.2*i/38); put('mm',t,c,.10,.6-1.2*i/38); put('ml',t,c,.05); strike(i,t,.16+.30*(i/38)**2,True)
# the slab gives: stick-slip groan under a rising cluster
n=int((DOWN-GO)*SR); x=np.arange(n)/n; r2=np.cumsum((7+26*x**1.6)*(1+.5*np.sin(np.arange(n)/SR*1.7)+.3*np.sin(np.arange(n)/SR*4.1)))/SR; imp=(np.diff(np.floor(r2),prepend=0)>0)*(.4+R.rand(n)); g1=ss_.fftconvolve(imp,modal(58,[1,1.62,2.41,3.9,6.2,9.7],[1,.9,.8,.5,.3,.2],[.16,.12,.09,.05,.03,.015],int(.6*SR)))[:n]; fg=34+14*np.sin(x*9)+10*np.sin(x*23+1)+26*x; saw=ss_.sawtooth(2*np.pi*np.cumsum(fg)/SR); g2=bp(saw,90,160)*.8+bp(saw,260,380)*.5+bp(saw,620,800)*.22; e=np.interp(x,[0,.03,.45,.8,.97,1],[0,.45,.6,.95,1,.3]); y=np.tanh((g1*.8+g2*1.1)*1.2)*e; put('fx',GO,y,.135); put('l',GO,y,.10); put('m',GO,y,.05)
put('fx',GO,lp(noise(n,True),60)*(e*.9)[:,None],.75)
for k,(a,m) in enumerate(((0,'D'),(.22,'A'),(.40,'E'),(.55,'G'),(.68,'A'),(.80,'B'),(.90,'D'))):
    t0=GO+.5+a*(SUN-GO-.5); mm=[38,45,52,55,57,59,62][k]; d=SUN-.16-t0; chord('mus',t0,SUN-.16,[mm,mm+12,mm+24] if k else [38,50],.075,([0,d],[300,400+2600*(a+.1)]),a=min(2.5,d*.8),r=.06,vib=.5,seed=40+k,send='ml',sg=.45,sw=([0,d*.6,d],[.5,.75,1.35]))
d=min(3.4,.5*(SUN-GO)); n=int(d*SR); x=np.arange(n)/n; put('mus',SUN-.12-d,sweepn(n,350*18**x,.55)*(x**3.)[:,None]*np.clip((1-x)/.01,0,1)[:,None],.13)
# light splits the slab: cracks race up it, each higher than the last, until it all catches at once
import scene as _sc
n=int((IG-GO+.12)*SR); x=np.arange(n)/SR; tc=np.array([clock.scene(GO+q) for q in np.arange(0,n/SR+.02,.01)]); cl=np.interp(x,np.arange(len(tc))*.01,[min(_sc.climb(q),1.15) for q in tc]); y=np.zeros((n+SR,2)); rate=26+150*cl; hit=np.where((np.diff(np.floor(np.cumsum(rate*(.5+R.rand(n)))/SR),prepend=0)>0))[0]
for a in hit:
    c=cl[a]; fr=(700+5200*c)*(.55+.9*R.rand()); m=int((.02+.05*R.rand())*SR); z=modal(fr,[1,1.71,2.63,3.9],[1,.7,.5,.3],[.006+.010*R.rand(),.005,.003,.002],m); z[:200]+=noise(200)*.8*np.linspace(1,0,200); pn=np.clip(.5+.35*R.randn(),0,1); g_=R.rand()**2.2*(.5+.9*c); y[a:a+m,0]+=z*g_*math.cos(pn*1.57); y[a:a+m,1]+=z*g_*math.sin(pn*1.57)
put('fx',GO,y,.20); put('m',GO,y,.10); put('l',GO,y,.06)
for k,c in enumerate((.10,.27,.46,.68,.92)):   # the big splits
    j=np.where(cl>=c)[0]
    if len(j): a=GO+j[0]/SR; n2=int(1.2*SR); z=bp(noise(n2,True),240+500*c,7000)*env(n2,.0005,.05)[:,None]*1.3+modal(hz(50+7*k),[1,2.01,3.4,5.2],[.8,.5,.4,.3],[.30,.2,.1,.05],n2)[:,None]*.8+drop(160,60,.02,.12,n2)[:,None]; put('fx',a,z,.16+.03*k); put('l',a,z,.07); e_=cel([62,69,74,81,86][k]+12,1.0); put('mus',a,e_,.09); put('ml',a,e_,.08)
n2=int((IG-GO)*SR); x=np.arange(n2)/n2; y=sum(np.sin(2*np.pi*np.cumsum(hz(m)*2**(x**1.4*[1,1,1,1][k]))/SR+k)*(.5+.5*np.sin(2*np.pi*(6+9*x)*x*(IG-GO)+k)) for k,m in enumerate((62,69,74,81)))*x**2*np.clip((1-x)/.02,0,1); put('mus',GO,y,.035); put('ml',GO,y,.05)
y=slam(IG,.62,.9); put('l',IG,y,.10); chord('mus',IG,SUN-.16,[26,38,45,50,57,62,69,74],.20,([0,.08,1.4,SUN-IG],[900,4200,1500,3800]),a=.02,r=.06,vib=.4,seed=620,send='ml',sg=.5,sw=([0,.5,1.8,SUN-IG],[1.2,.8,.5,1.15]))
for k in range(14): c=cel([74,81,86,88,93,98][k%6],1.1); t=IG+.02+k*.055; put('mus',t,c,.055*np.exp(-k*.10),-.8+1.6*R.rand()); put('ml',t,c,.05)
# the landing: the air it displaced arrives a second later and goes over our heads
n=int(2.6*SR); x=np.arange(n)/SR; w_=np.exp(-((x-1.25)/np.where(x<1.25,.48,.45))**2); y=sweepn(n,160+900*w_,.8)*w_[:,None]+lp(noise(n,True),90)*w_[:,None]*1.6; put('fx',DOWN+.05,y,.30); put('l',DOWN+.05,y,.08)
# ------------------------------------------------------------------ night score: pads that change with the strikes
PB=[(0.,SI[1],'D A E',50,.034,700),(SI[1],SI[6],'D F A',50,.036,800),(SI[6],SI[11],'Bb D F',46,.040,850),(SI[11],SI[15],'F A C',41,.044,950),(SI[15],SI[19],'C E G',48,.050,1000),(SI[19],SI[22],'D F A',38,.058,1100),(SI[22],SI[25],'Bb D F',46,.062,1150),(SI[25],SI[27],'G Bb D',43,.064,1200),(SI[27],SI[29],'F A C',41,.068,1250)]+[(SI[i],SI[i+1],' '.join(block(i)[1].split()[:3]),None,.070+.0045*(i-29),1300+90*(i-29)) for i in range(29,38)]
for k,(a,b,ns,root,g,br) in enumerate(PB):
    ns=ns.split(); rt_=root or near(40,[ns[0]]); nt=[rt_]+[near(rt_+12+5*j,[n_]) for j,n_ in enumerate(ns)]+[near(rt_+26+4*j,[n_]) for j,n_ in enumerate(ns)]+([rt_-12] if k>=9 else []); L_=b-a; chord('mus',a,b,nt,g,([0,.12,L_*.4,L_],[br*(1.7 if k>4 else 1),br*1.5,br*.8,br*(1.25 if k>4 else .9)]),a=.06 if k>8 else min(1.8,.5*L_+.3),r=min(1.6,.6+.15*L_) if k<17 else .12,vib=.25,seed=k*9,send='ml' if k<17 else 'mm',sg=.55,sw=([0,L_*.45,L_],[1.,.72,1.18 if k>7 else .9]))
    if k>=9: chord('mus',a,b,[nt[1]+12,nt[2]+12,nt[3]+12],.030+.005*(k-9),([0,.05,.7],[3200,2600,900]),a=.015,r=.4,seed=200+k,send='ml',sg=.6,sw=([0,.25,1.2,L_],[1,.55,.18,.10]))   # brass on the blow
# little theme: asks in the dark, is answered in the light
for t,m,g in ((.28,81,.10),(.70,86,.10),(1.12,88,.12),(1.72,84,.07),(T(8.0)+.62,81,.05)): c=cel(m,1.1); put('mus',t,c,g*.8,.15); put('mm',t,c,g*.7,-.2); put('ml',t,c,g*.35)
# pulse under the chain from the wooden ones up: each strike answered by two plucks of the chord
for i in range(7,30):
    ns=block(i)[1].split(); L_=DT[i]; q=2 if L_<.64 else 3 if L_<.90 else 4
    for k in range(1,q): m=near(MID[i]+[0,12,7,16,19,24][k]+(12 if i>20 else 0),ns); c=cel(m,.5); put('mus',SI[i]+L_*k/q,c,.030,(-1)**k*.5); put('mm',SI[i]+L_*k/q,c,.035,(-1)**(k+1)*.5)
# what drives it: low strings cutting each wait into eights, then drums, louder the taller they get; the last wait before the slab ends in a roll
for i in range(17,38):
    ns=block(i)[1].split(); L_=DT[i]; q=4 if L_<1.0 else 6 if L_<1.5 else 8 if L_<2.2 else 12; s_=(i-17)/20.; lo=near(45,[ns[0]]); fi=near(lo+7,ns); oc=lo+12
    for k in range(q):
        if k==0 and i<24: continue
        m=[lo,lo,oc,lo,fi,lo,oc,fi][k%8]; n=int(.42*SR); ac=1.25 if k%4==0 else 1. if k%2==0 else .78; y=saws(hz(m),n,(420+1500*s_)*(.8+.5*k/q),.005,3,0,i*9+k)*env(n,.006,.085+.03*s_)[:,None]; t=SI[i]+L_*k/q; put('mus',t,y,(.062+.075*s_)*ac*(.55+.75*k/q)); put('mm',t,y,.035*ac)
        if i>=25 and k>0 and (k%2==0 or k>=q-3): n=int(.7*SR); u=(i-25)/12.; y=drop(150-30*u,58-10*u,.018,.13+.08*u,n)+bp(noise(n),200,2400)*env(n,.0006,.018)*.5; put('fx',t,y,(.038+.052*u)*(.45+.85*k/q),-.35+.7*(k%4)/3); put('l',t,y,.035)
for k in range(16): x=(k/16.)**.80; t=SI[37]+DT[37]*(.50+.48*x); n=int(.5*SR); y=drop(140,56,.016,.10,n)+bp(noise(n),220,3000)*env(n,.0005,.016)*.6; put('fx',t,y,.05+.12*x*x,-.5 if k%2 else .5); put('l',t,y,.03)
# city bells, sky creatures
for k,(t,m) in enumerate(((19.5,62),(21.6,57),(23.2,65),(25.0,62),(26.4,69),(28.3,57),(30.0,62),(31.9,65),(34.1,57))): t=Z(t); y=bell(hz(m),1.5); put('amb',t,y,.013,-.6+.15*k); put('l',t,y,.030,-.5+.12*k)
for k in range(8):
    t=Z(33.+k*3.3+R.rand()); d=2.2+1.6*R.rand(); n=int(d*SR); x=np.arange(n)/n; m0=[69,74,76,81,72,77][k%6]+(0 if k%2 else -12); f=hz(m0)*2**((1.6*np.sin(np.pi*x*(.7+R.rand()*.6))-.6)/12*2); y=np.sin(2*np.pi*np.cumsum(f*(1+.006*np.sin(2*np.pi*5.1*x*d)))/SR)*np.sin(np.pi*x)**1.6; put('ml',t,y,.034,-.8+1.6*R.rand()); put('amb',t,y,.006,0)
# ------------------------------------------------------------------ sunrise
DM=[26,38,45,50,57,62,66,69]; HI=[74,78,81,86,90]
L_=DOWN+1.2-SUN; chord('mus',SUN,SUN+L_,DM,.25,([0,.5,2.5,L_],[900,3600,5200,2600]),a=.05,r=2.6,vib=.35,seed=300,send='ml',sg=.6,sw=([0,.9,L_],[1.,1.15,.85])); chord('mus',SUN,SUN+L_,HI,.115,([0,1.2,L_],[1800,6500,4200]),a=.35,r=3.,vib=.9,seed=330,send='ml',sg=.8)
n=int(4.5*SR); put('mus',SUN,hp(noise(n,True),3500)*env(n,.02,1.1)[:,None],.085); put('ml',SUN,hp(noise(n,True),4500)*env(n,.02,.8)[:,None],.03); put('fx',SUN,drop(95,37,.06,1.2,n),.40)
for k in range(22): m=[74,78,81,86,88,90,93,98][k%8]; c=cel(m,1.3); t=SUN+.05+k*.135; put('mus',t,c,.060*np.exp(-k*.05),-.7+1.4*R.rand()); put('ml',t,c,.05)
# dive: passing each domino plays its note, so the fall of the chain becomes a climb
MAJ='D E Fs A B'.split(); td=np.arange(cam.T_DIVE,cam.T_HOME,.002); ud=np.array([cam.ucam(x) for x in td]); last=0
for i in range(37,-1,-1):
    j=np.where(ud<=i)[0]
    if not len(j): continue
    t=T(td[j[0]]); m=near(99-1.85*i,MAJ); m=m if m>last else [k for k in range(last+1,last+6) if k%12 in [PC[x] for x in MAJ]][0]; last=m; c=cel(m+(12 if m<55 else 0),.8); h_=saws(hz(m),int(.9*SR),([1800]),.004,3,0,i)*env(int(.9*SR),.004,.28)[:,None]; put('mus',t,c,.10,-.7+1.4*(i%5)/4); put('mus',t,h_,.075); put('ml',t,c,.06); put('mm',t,h_,.05)
DC=[('D Fs A',38,0.,.16),('A Cs E',45,.16,.32),('B D Fs',47,.32,.48),('G B D',43,.48,.64),('D Fs A',45,.64,.78),('A D E',45,.78,.90),('D Fs A',50,.90,1.06)]; DL=HM-DOWN
for k,(ns,rt_,a,b) in enumerate(DC):
    ns=ns.split(); t0=DOWN+.4+a*DL; t1=DOWN+.4+b*DL; f=1-.66*a; nt=[rt_]+[near(rt_+12+5*j,[x]) for j,x in enumerate(ns)]+[near(rt_+24+5*j,[x]) for j,x in enumerate(ns)]; chord('mus',t0,t1,nt,.135*f,2600*f+500,a=.25,r=.8,vib=.4,seed=400+k,send='ml',sg=.55)
n=int((HM-DV+.8)*SR); x=np.arange(0,n,480)/SR; mo=np.array([min(shot_m,160.) for shot_m in [__import__('shot').motion(clock.scene(DV+q),1/60.) for q in x]]); mo=np.interp(np.arange(n)/SR,x,mo)/120.; mo=mo*np.clip(np.arange(n)/SR/.8,0,1)*np.clip((n-np.arange(n))/SR/.9,0,1); put('fx',DV,sweepn(n,250+1500*mo,.9)*(mo**1.3)[:,None],.075)
# ------------------------------------------------------------------ home: morning
chord('mus',HM-.2,OFF+.6,[50,57,62,66,69],.052,1500,a=1.6,r=2.2,vib=.25,seed=500,send='ml',sg=.7); chord('mus',OFF,EC+.15,[43,50,59,62,66,69,74],.070,([0,EC-OFF],[1300,3000]),a=1.5,r=.5,vib=.35,seed=520,send='ml',sg=.7,sw=([0,EC-OFF],[.7,1.15])); chord('mus',EC+.55,END-1.5,[38,45,50,57,62,66,69,74,81],.125,([0,.6,3.],[1200,4200,1700]),a=.16,r=1.45,vib=.35,seed=540,send='ml',sg=.75)
for t,m,g in ((HM+.55,81,.10),(HM+.98,86,.10),(HM+1.41,88,.11),(HM+1.97,90,.12),(HM+2.75,93,.10),(HM+3.2,88,.07),(OFF+.1,86,.09),(OFF+.5,90,.10),(OFF+.9,93,.11),(OFF+1.7,95,.10),(OFF+2.5,93,.10),(OFF+3.3,98,.12),(EC+.62,90,.12),(EC+.80,93,.12),(EC+1.02,98,.14)): c=cel(m,1.3)*.62; put('mus',t,c,g,.1); put('mm',t,c,g*.7,-.2); put('ml',t,c,g*.5)
for k in range(26): t=HM+.5+2.8*R.rand(); c=cel(98+[0,2,4,7,9][R.randint(5)],.25); put('ml',t,c,.016,-1+2*R.rand()); n=int(.25*SR); put('amb',t,bp(noise(n),1800,7000)*np.hanning(n),.006,-.8+1.6*R.rand())   # petals
n=int(.35*SR); put('fx',OPN,modal(1700,[1,2.3,4.1],[.5,.4,.2],[.02,.012,.006],n)+bp(noise(n),1500,8000)*env(n,.02,.05)*.35,.16); put('s',OPN,modal(1700,[1,2.3],[.5,.4],[.02,.012],n),.10)
a,b=OPN+.25,END; n=int((b-a)*SR); x=np.arange(n)/SR; fb=88*(1+.05*np.sin(2*np.pi*1.3*x)+.035*np.sin(2*np.pi*3.7*x+1))*np.interp(x,[0,.4,OFF-a,OFF-a+.6,n/SR],[.55,.9,1.,1.22,1.16]); p=2*np.pi*np.cumsum(fb)/SR; y=sum(np.sin(k*p+k*k*.7)/k**.85*(1.25 if k%2==0 else .8) for k in range(1,26))*(1+.25*np.sin(p/2)); y=bp(y,130,4200)
ds=np.array([np.linalg.norm(world.bugstate(clock.scene(a+q))[2]-cam.base(clock.scene(a+q))['pos']) for q in np.arange(0,n/SR,.05)]); dd=np.interp(x,np.arange(0,n/SR,.05),ds); am=np.interp(x,[0,.35,n/SR],[0,1,1])*np.minimum(1.4,(.035/dd)**1.05); pan=np.interp(x,[0,OFF-a+1.5,n/SR],[.25,.35,-.15]); y=y*am; y=np.stack([y*np.cos((pan+1)*np.pi/4),y*np.sin((pan+1)*np.pi/4)],1); put('fx',a,y,.040); put('s',a,y,.02)
# ------------------------------------------------------------------ places
A=np.zeros((N,2)); cr=np.zeros(N)
def _up(kv):
    x=[kz(q[0]) for q in kv]; assert all(b>a for a,b in zip(x,x[1:])),('keys out of order',x)
def lv(*kv):
    _up(kv); return np.interp(tt,[kz(k[0]) for k in kv],[k[1] for k in kv])
for v in range(5):
    f=3900+620*v+90*R.randn(); per=.62+.23*R.rand(); g=(np.mod(tt+R.rand()*per,per)/per); ch_=(g<.42)*np.sin(np.pi*np.clip(g/.42,0,1))**.5*(.5+.5*np.sign(np.sin(2*np.pi*(27+3*v)*tt))); y=np.sin(2*np.pi*f*tt+.3*np.sin(2*np.pi*31*tt))*lp(ch_,180); p=.1+.8*v/4; A+=y[:,None]*np.array([math.cos(p*1.57),math.sin(p*1.57)])*(.011+.004*R.rand())*(lv((0,1),(9,.9),(15,.45),(21,0),(SH+.9,0),(SH+1.45,.28),(PU,.28),(PU+.5,0),(END,0)))[:,None]
w=noise(N,True); lfo=lambda f,s:.6+.4*np.sin(2*np.pi*f*tt+s)
A+=bp(w,180,900)*(.020*lfo(.13,0)*lv((0,.5),(14,.6),(26,1.),(46,1.5),(58,1.8),(66,1.),(74,.25),(SH,.1),(SH+.5,0),(HM-3,0),(HM+1,.55),(END,.55)))[:,None]
A+=bp(noise(N,True),60,220)*(.050*lfo(.09,1)*lv((0,.2),(20,.5),(40,1.),(60,1.4),(78,1.6),(SH,1.),(SH+1.5,.0),(GO,.1),(DOWN,.6),(HM-2,.3),(HM+2,.12),(END,.1)))[:,None]
A+=bp(noise(N,True),350,2600)*(.030*np.clip(np.sin(2*np.pi*.16*tt)*.6+.4,0,1)**1.5*lv((0,0),(45,0),(51,1),(58,.8),(64,0),(END,0)))[:,None]
A+=sum(np.sin(2*np.pi*f*tt+p)*a for f,p,a in ((36.7,0,.5),(55.1,1,.35),(73.6,2,.3),(110.4,.5,.12)))[:,None]*np.array([1.,.95])*(.055*lv((0,0),(58,0),(70,1.),(SH,1.),(SH+.8,0),(END,0)))[:,None]
A+=(np.sin(2*np.pi*hz(93)*tt)+.5*np.sin(2*np.pi*hz(93)*1.003*tt))[:,None]*np.array([1.,.8])*(.010*lv((0,0),(SH+.02,0),(SH+.4,1),(PU-.1,.25),(PU+.3,0),(END,0)))[:,None]   # the ear after the blow
B['amb'][:N]+=A
def birds(t0,t1,n,g):
    for k in range(n):
        t=t0+(t1-t0)*R.rand()**.8; sp=R.randint(4); p=-.9+1.8*R.rand(); f0=[2600,3400,4300,2100][sp]*(1+.1*R.randn())
        for j in range([3,6,2,4][sp]):
            d=[.09,.045,.22,.12][sp]; m=int(d*SR); x=np.arange(m)/m; f=f0*(1+[.25*np.sin(np.pi*x),.35*(1-x),.18*np.sin(6.28*3*x)*(1-x)+.1*x,-.3*x+.15*np.sin(np.pi*x)][sp]+.05*j*(-1)**j); y=np.sin(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*x)**.8; q=t+j*d*[1.5,1.7,1.4,1.25][sp]; put('amb',q,y,g*(.5+.5*R.rand()),p); put('m',q,y,g*.7,-p)
birds(HM-1.,END-1.5,46,.011); birds(HM+1.5,END-1.,14,.020)
# ------------------------------------------------------------------ rooms and mix
def ir(rt,n,lo,hi,pre,seed):
    r=np.random.RandomState(seed); m=int(n*SR); t=np.arange(m)/SR; y=r.randn(m,2); a=lp(y,900)*np.exp(-6.9*t/rt)[:,None]*1.5+hp(lp(y,hi),900)*np.exp(-6.9*t/(rt*.55))[:,None]; a=hp(a,lo)*np.minimum(1,t/(.004+.02*rt))[:,None]; a=np.concatenate([np.zeros((int(pre*SR),2)),a]); return a/np.sqrt((a**2).sum(0).mean())
def rev(x,I): return np.stack([ss_.oaconvolve(x[:,c],I[:,c])[:len(x)] for c in (0,1)],1)
I=dict(s=ir(.55,.7,200,9000,.004,1),m=ir(2.3,2.6,120,6500,.018,2),l=ir(7.,6.5,70,4200,.05,3)); wet={'s':I['s'],'m':I['m'],'l':I['l'],'mm':I['m'],'ml':ir(5.2,5.,140,6000,.03,4)}
fx=B['fx']+rev(B['s'],wet['s'])*.8+rev(B['m'],wet['m'])*.8+rev(B['l'],wet['l'])*.8; mu=B['mus']+rev(B['mm'],wet['mm'])*.8+rev(B['ml'],wet['ml'])*.9; am=B['amb']
fx,mu,am=fx[:N],mu[:N],am[:N]
# the blow that gives nothing back: everything falls away after it. the breath before the sun. the eclipse
hush=lv((0,1),(SH+.75,1),(SH+1.45,.10),(PU-.06,.10),(PU-.01,1),(END,1)); gap=lv((0,1),(SUN-.17,1),(SUN-.12,.12),(SUN-.01,.12),(SUN,1),(END,1)); ec=lv((0,1),(EC-.35,1),(EC+.05,.35),(EC+.45,.35),(EC+.62,1),(END,1))
duck=np.ones(N); ev=ss_.sosfiltfilt(ss_.butter(1,6,'low',fs=SR,output='sos'),np.abs(fx).max(1)); 
def ride(x,kv,k=.8,sg=1.1,mx=16.):
    'slow fader toward a target level curve (dB rms), leaving the blows their own shape'
    from scipy.ndimage import gaussian_filter1d as gf1
    _up(kv); h=480; m=len(x)//h; p=(x[:m*h]**2).mean(1).reshape(m,h).mean(1); lev=10*np.log10(gf1(p,sg*SR/h)+1e-9); tg=np.interp(np.arange(m)*h/SR,[kz(q[0]) for q in kv],[q[1] for q in kv]); g=np.clip((tg-lev)*k,-mx,mx); g=np.where(lev<-58,0,g); g=gf1(g,.12*SR/h); return 10**(np.interp(np.arange(len(x))/SR,np.arange(m)*h/SR,g)/20)
gf=ride(fx,((0,-44),(T(6.5),-36),(T(10.1),-29),(T(11.3),-30),(15,-27),(25,-23.5),(40,-20.5),(60,-18),(78,-16),(SH,-8),(SH+1.4,-14),(PU-.05,-28),(GO,-21),(IG-.15,-18),(IG+.1,-11),(IG+1.3,-21),(SUN-1,-20),(SUN,-16),(DOWN-.3,-13),(DOWN+.5,-9.5),(DOWN+1.6,-13),(DV+6,-22),(HM-1,-36),(HM+1.3,-43),(OPN,-34),(OFF+1,-31),(END,-46)),.8)
gm=ride(mu,((0,-31),(T(7.0),-34),(T(10.5),-33),(14,-30),(25,-27),(40,-25.5),(55,-23.5),(70,-21.5),(SH-1,-19),(SH+1.45,-40),(PU+.02,-27),(GO-.1,-17.5),(GO+.7,-26),(IG-.15,-20),(IG+.15,-15),(IG+1.7,-23),(SUN-1.6,-21),(SUN-.4,-16.5),(SUN+.4,-11.5),(DOWN,-12.5),(DV+6,-17),(HM-2,-22),(HM+2,-27),(OFF,-24.5),(EC-.4,-21),(EC+1,-16),(END-2,-20),(END,-24)),.85,.8); fx=fx*gf[:,None]; mu=mu*gm[:,None]; ev=ev*gf; duck=1/(1+np.clip(ev-.12,0,9)*1.0)
br_=np.ones(N); hit=np.ones(N); under=np.ones(N)
for i in range(8,39):   # a short breath before each blow and a lift on its first instant, so the quick ones still land
    u=min(1.,(i-7)/5.)*min(1.,max(0.,(33-i)/6.)); a=int(SI[i]*SR); k=int(.30*SR); x=np.arange(k)/SR; hit[a:a+k]*=1+.75*u*np.exp(-x/.05); under[a:a+k]*=1-.42*u*np.minimum(1,x/.004)*np.exp(-x/.11)
    d=10**(-(3+9*max(i-15,0)/23.+2.5*u)/20); a=int(SI[i]*SR); k=int((.05+.07*max(i-15,0)/23.)*SR); q=int(.02*SR); br_[a-k-q:a-k]=np.linspace(1,d,q); br_[a-k:a-12]=d; br_[a-12:a]=1.

mix=(fx*(hush*gap*br_*hit)[:,None]+mu*(hush*gap*ec*duck*br_*under)[:,None]+am*(.35+.65*ec)[:,None]); e2=lv((0,0),(.25,1),(END-1.2,1),(END-.03,0),(END,0))
mix=hp(mix,27); mix=mix-.35*lp(mix,55,1); mix=mix*e2[:,None]
def comp(x,th=.30,ratio=1.7,a=.020,r=.30):
    e=np.abs(x).max(1); e=_env(e,math.exp(-1/(a*SR)),math.exp(-1/(r*SR))); g=np.where(e>th,(np.maximum(e,1e-9)/th)**(1/ratio-1),1.); return x*g[:,None]
@njit(cache=True)
def _env(e,a,r):
    y=np.zeros_like(e); s=0.
    for i in range(len(e)): c=a if e[i]>s else r; s=c*s+(1-c)*e[i]; y[i]=s
    return y
def limit(x,ceil=.84,look=.004,rel=.12):
    up=ss_.resample_poly(x,4,1,axis=0); p=np.abs(up).max(1)[:len(x)*4].reshape(-1,4).max(1); need=np.minimum(1,ceil/np.maximum(p,1e-9)); k=int(look*SR); from scipy.ndimage import minimum_filter1d,uniform_filter1d; m=minimum_filter1d(need,2*k+1); g=-_env(-np.minimum(m,1)+1,0.,math.exp(-1/(rel*SR)))+1; g=np.minimum(uniform_filter1d(g,k),1); return x*g[:,None]
if __name__=='__main__':
    import subprocess,sys
    x=comp(mix); G=float(sys.argv[1]) if len(sys.argv)>1 else 1.45; x=limit(x*G); O='/content/megascale-world/out/'; wf.write(O+'sound.wav',SR,(np.clip(x,-1,1)*(2**31-1)).astype(np.int32)); np.save(O+'sound_bus.npy',np.stack([np.sqrt((ss_.decimate((q**2).mean(1),48*10) if False else (q[:N//4800*4800]**2).mean(1).reshape(-1,4800).mean(1))) for q in (fx,mu,am,x)]))
    print('marks',dict(SH=SH,GO=GO,SUN=SUN,DOWN=DOWN,DV=DV,HM=HM,OPN=OPN,OFF=OFF,EC=EC,END=END)); print('notes',MID)
    print(subprocess.run(['ffmpeg','-hide_banner','-nostats','-i',O+'sound.wav','-af','ebur128=peak=true','-f','null','-'],capture_output=True,text=True).stderr[-700:])
