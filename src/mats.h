struct Mat { float3 alb; float rough; float metal; float spec; float3 emi; float3 n; float trans; float3 tcol; float sheen; int type; float ior; bool emiAll; bool thin; float alpha; };
FN float3 c3(uint32_t c){ float3 v=f3((c&255)/255.f,((c>>8)&255)/255.f,((c>>16)&255)/255.f); return v*v; } // gamma 2
FN float ca(uint32_t c){ return (c>>24)/255.f; }
// bump: perturb normal by gradient of scalar field evaluated in object space
#define BUMP(N,EXPR,Q,E_,AMP) { float3 _t,_b; onb0(N,_t,_b); auto _h=[&](float3 q)->float{ return EXPR; }; float _e=E_; float _h0=_h(Q), _h1=_h(Q+_t*_e), _h2=_h(Q+_b*_e); N=norm(N-(_t*(_h1-_h0)+_b*(_h2-_h0))*((AMP)/_e)); }
FN void onb0(float3 n,float3&t,float3&b){ float s=copysignf(1.f,n.z); float a=-1/(s+n.z); float c=n.x*n.y*a; t=f3(1+s*n.x*n.x*a,s*c,-s*n.x); b=f3(c,s+n.y*n.y*a,-n.y); }
FN bool pipMask(float2 q,int n,float&d){ // q in half-cell coords (-.25...25); returns distance to nearest pip centre
  d=9; const float k=.135f; auto P_=[&](float x,float y){ float e=length(q-f2(x*k,y*k)); if(e<d) d=e; }; if(n&1) P_(0,0); if(n>=2){P_(-1,1);P_(1,-1);} if(n>=4){P_(1,1);P_(-1,-1);} if(n>=6){P_(-1,0);P_(1,0);} return d<.052f; }
#include "domino.h"
FN float3 waveN(float3 q,float foot,float t,float amp){ // q metres
  float3 n=f3(0,1,0); float gx=0,gz=0; float f=1.f/60.f; float a=1; for(int i=0;i<9;i++){ float w=foot*f; float k=clampf(1.4f-2.5f*w,0,1); if(k>0){ float an=i*2.4f+1; float2 dr=f2(cosf(an),sinf(an)); float ph=(q.x*dr.x+q.z*dr.y)*f*6.283f+t*sqrtf(9.8f*f*6.283f)*.8f; float3 nq=f3(q.x*f*1.7f,t*.15f+i,q.z*f*1.7f); float m=gn(nq); float c=cosf(ph+m*5)*a*k; gx+=dr.x*c; gz+=dr.y*c; } f*=1.9f; a*=.93f; } return norm(f3(-gx*amp,1,-gz*amp)); }
FN void getMat(const Hit&h,float3 p,float3 wo,float3 n,float3 ng,float foot,bool back,Mat&m,Rng&R,int dep){
  const Geo&g=*h.g; m.alb=c3(h.col); m.rough=.8f; m.metal=0; m.spec=1; m.emi=f3(0); m.n=n; m.trans=0; m.tcol=f3(1); m.sheen=0; m.type=0; m.ior=1.33f; m.emiAll=false; m.thin=false; m.alpha=1; float A=ca(h.col); uint32_t hs=pcg(h.uid*2654435761u+17u); float fo=foot/fmaxf(h.oscale,1e-20f); // footprint in object units
  switch(g.mat){
  case 0: { // vertex colour, alpha = roughness
    m.rough=A; float v=.82f+.36f*u01(hs); m.alb=m.alb*v; if(g.flags&1){ float nn=fbmw(h.op*g.p0,5,fo*g.p0); m.alb=m.alb*(1+.9f*nn); if(dep==0&&(g.flags&2)){ float f=g.p0; float3 q=h.op*f; BUMP(m.n,fbmw(q,5,fo*f),q,.04f+fo*f,.35f) } } break; }
  case 1: { // terrain
    float hb=g.scale; float3 q=h.op*hb; float fm=foot*P.S; float r=length(f3(q.x,0,q.z)); 
    if(A<.5f){ // water; depth in A
      float dpt=1-A*2; float3 deep=f3(.004f,.018f,.030f), sh=f3(.03f,.12f,.12f); m.alb=lerp3(sh,deep,sqrtf(dpt)); m.rough=.06f+clampf(fm/400.f,0,.22f); m.spec=.7f; float am=.10f*clampf(r/30.f,0.15f,1.f); m.n=waveN(q,fm,P.time*P.ux[3],am); if(dep>0) m.rough=.2f; float foam=smooth(.80f,1.f,A*2)*smooth(-.05f,.25f,fbmw(q*(.02f),6,fm*.02f)+.1f); m.alb=lerp3(m.alb,f3(.55f),foam*.7f); m.rough=lerp(m.rough,.7f,foam); if(P.ux[20]>0){ float sw=fbmw(q*(1.f/5200.f)+f3(0,P.time*.02f,0),7,fm/5200.f); float3 qq=q*(1.f/1900.f)+f3(sw*2.6f,0,-sw*2.2f); float rr=1-fabsf(fbmw(qq,7,fm/1900.f))*5.f; float pl=smooth(.25f,1.f,rr)*smooth(-.12f,.25f,fbmw(q*(1.f/14000.f)+f3(5),4,fm/14000.f)); m.emi=lerp3(f3(.03f,.55f,.60f),f3(.10f,.25f,.95f),clampf(.5f+sw*2,0,1))*(pl*P.ux[20]); } break; }
    float base=1.f/(.25f*r+1e-9f); // noise follows the local radius so detail exists at every scale
    float f0=powf(2.f,floorf(log2f(base))); float3 qq=q*f0; float n1=fbmw(qq*2.f,dep==0?11:4,fm*f0*2.f); float n2=fbmw(qq*9.f+f3(7),dep==0?8:2,fm*f0*9.f); m.alb=m.alb*clampf(1+1.1f*n1+.9f*n2,.25f,2.2f); m.rough=.92f; m.spec=.5f;
    if(dep==0){ float fr=f0*14; float3 q2=q*fr; float rk=1; BUMP(m.n,fbmw(q,8,fm*fr),q2,.03f+fm*fr,.34f*rk) }
    float li=(A*255-128)/127.f; if(li>.02f&&P.ux[4]>0){ // settlement lights seen from far: cells of 40 m
      float cell=P.ux[5]; float wf=fm/cell; float3 e=f3(0); float lod=clampf(wf*1.2f-.3f,0,1); if(lod<1){ float3 qc=f3(q.x/cell,0,q.z/cell); float3 ic=floor3(qc); uint32_t hh=h3((int)ic.x,7,(int)ic.z); float3 c=f3(.2f+.6f*u01(pcg(hh)),0,.2f+.6f*u01(pcg(hh+9))); float3 dd=qc-ic-c; float on=u01(pcg(hh+3))<li*li*.8f?1.f:0.f; float w2=.055f+wf*.55f; float s=expf(-dot(dd,dd)/(w2*w2))*(.0055f/(w2*w2)); e=e+lerp3(f3(1,.55f,.18f),f3(1,.75f,.4f),u01(pcg(hh+5)))*(s*on*3.2f);} e=lerp3(e,f3(1,.55f,.20f)*(li*.10f),lod); m.emi=e*P.ux[4]; }
    break; }
  case 2: { // leaf: two sided, translucent. alpha: 0..1 emission mask
    float v=.7f+.6f*u01(hs), w=u01(pcg(hs)); m.alb=m.alb*lerp3(f3(v),f3(v*1.15f,v*.95f,v*.7f),w); m.rough=g.p0>0?g.p0:.5f; m.trans=.38f; m.tcol=f3(1.15f,1.25f,.55f); if(A>.01f&&(g.flags&4)){ m.emi=c3(h.col)*(A*g.scale*P.ux[6]); } break; }
  case 3: dominoMat(h,p,wo,fo,foot,m,R,dep); break;
  case 4: { float fl=1; if(g.flags&1){ fl=.85f+.15f*sinf(P.time*7+u01(hs)*50)*sinf(P.time*11+u01(hs)*20);} m.emi=m.alb*(g.p0*fl*P.ux[1]); m.alb=m.alb*.3f; break; }
  case 5: { // lake/puddle plane with real waves; q metres
    float3 q=toM(p); float fm=foot*P.S; m.alb=f3(.006f,.02f,.026f); m.rough=.03f; m.spec=.6f; m.n=waveN(q*(60.f/fmaxf(g.scale,1e-6f)),fm*60.f/fmaxf(g.scale,1e-6f),P.time,g.p0); break; }
  case 6: { // beetle shell & wet things: lacquer. alpha = roughness
    m.rough=A*.6f; m.spec=1.4f; float nn=fbmw(h.op*g.p0,4,fo*g.p0); m.alb=m.alb*(1+.35f*nn); if(dep==0&&(g.flags&1)){ float f=g.p0*5; float3 q=h.op*f; BUMP(m.n,fbmw(q,3,fo*f),q,.05f+fo*f,.05f) } break; }
  case 7: { // facade: vcol wall, windows by object-space grid in metres (scale = object unit in m). alpha>0.5 => window wall
    float3 q=h.op; float u=fabsf(h.on.x)>fabsf(h.on.z)?q.z:q.x; float vv=q.y; float lay=fbmw(q*1.3f,5,fo*1.3f); float v=.75f+.5f*u01(hs); m.alb=m.alb*v*(1+.8f*lay); m.rough=.85f; if(A>.5f&&fabsf(h.on.y)<.5f){ float ws=g.p0; float2 c=f2(u/ws,vv/(ws*1.25f)); float2 ic=f2(floorf(c.x),floorf(c.y)); float2 fc=c-ic; uint32_t wh=h3((int)ic.x+(h.on.x>0?31:0)+(h.on.z>0?57:0),(int)ic.y,(int)(hs&1023)); float aa=fo/ws; float sx=.18f,sy=.28f; float mx=smooth(sx-.0f+aa,sx-aa-.001f,fabsf(fc.x-.5f)), my=smooth(sy+aa,sy-aa-.001f,fabsf(fc.y-.5f)); float arch=length(f2((fc.x-.5f)/sx,fmaxf(0,(fc.y-.5f-sy*.45f))/(sy*.55f)));  float mk=mx*my*(arch<1?1:0); if(aa>.5f) mk=.2f; float on=u01(wh)<P.ux[7]+g.scale?1.f:.0f; if(aa>1.2f) on=P.ux[7]+g.scale; float fr=(fabsf(fc.x-.5f)<.018f||fabsf(fc.y-.5f)<.018f)&&aa<.05f?.25f:1; float3 wc=lerp3(f3(1,.50f,.14f),f3(1,.70f,.32f),u01(pcg(wh))); float br=.5f+1.0f*u01(pcg(wh+3)); m.emi=wc*(mk*on*br*fr*3.0f*P.ux[1]); m.alb=lerp3(m.alb,f3(.03f),mk); m.rough=lerp(m.rough,.15f,mk);} break; }
  case 8: { m.type=1; m.ior=g.p0; m.alb=f3(.98f,.99f,1.0f); break; }
  case 9: { // glowing fungus: alpha = glow
    float v=.8f+.4f*u01(hs); float3 base=m.alb; float fb=fbmw(h.op*7.f,4,fo*7); m.alb=m.alb*(1+.5f*fb)*v; m.rough=.35f; m.trans=.25f; m.tcol=f3(1); float pulse=.8f+.2f*sinf(P.time*1.3f+u01(hs)*6.28f); float hue=u01(pcg(hs+5)); float3 gc=lerp3(f3(.10f,.85f,1.0f),f3(.25f,.45f,1.0f),hue); if(g.flags&2) gc=hue<.5f?lerp3(f3(.80f,.22f,1.f),f3(1.f,.35f,.55f),hue*2):lerp3(f3(.12f,.8f,.95f),f3(.25f,.45f,1.f),hue*2-1); m.emi=gc*(A*A*g.scale*pulse*P.ux[6]); if(g.flags&2){ float k=1-fabsf(dot(n,wo)); m.alpha=clampf(.13f+.85f*k*k+A*A*.55f,0,1); m.trans=.6f; m.alb=m.alb*.8f; m.rough=.25f; } break; }
  case 10: { // snow/ice props
    m.alb=f3(.8f,.85f,.92f); m.rough=.5f; break; }
  case 11: { // thin membrane wing
float k=1-fabsf(dot(n,wo)); float z=h.op.z; float le=smooth(.30f,.0f,fabsf(h.op.x+.10f*z*z-.06f)); float rib=.5f+.5f*sinf((h.op.x+.10f*z*z)*70.f/(.35f+z)); m.alb=lerp3(f3(.98f,.74f,.42f),f3(.42f,.20f,.07f),le*.6f+rib*rib*rib*.25f); m.rough=.16f; m.spec=1.6f; m.trans=.80f; m.tcol=f3(1.f,.82f,.52f); m.alpha=clampf(.42f+.30f*le+.35f*k*k+.12f*rib,0,1); float fs=fmaxf(-dot(wo,P.sun),0.f); fs=fs*fs; m.emi=f3(1.f,.56f,.17f)*(P.sunE*(.045f+.30f*fs*fs)*(1-.55f*le)*(.75f+.5f*rib)*P.ux[26]); break; }
  case 12: { // matte metal/lacquer, alpha roughness
    m.metal=1; m.rough=A; float nn=fbmw(h.op*g.p0,5,fo*g.p0); m.rough=clampf(A+.3f*nn,.08f,1); m.alb=m.alb*(1+.6f*nn); break; }
  } }
