#include <optix.h>
#include <cuda_runtime.h>
#include "shared.h"
#include "vec.h"
extern "C" { __constant__ Params P; }
#define PI 3.14159265f
FN uint32_t pcg(uint32_t v){ uint32_t s=v*747796405u+2891336453u; uint32_t w=((s>>((s>>28)+4))^s)*277803737u; return (w>>22)^w; }
struct Rng { uint32_t s; __device__ __forceinline__ float f(){ s=s*747796405u+2891336453u; uint32_t w=((s>>((s>>28)+4))^s)*277803737u; w=(w>>22)^w; return (w>>8)*(1.f/16777216.f); } };
FN float u01(uint32_t h){ return (h>>8)*(1.f/16777216.f); }
// Owen-scrambled sobol 2D (first dims)
FN uint32_t rev(uint32_t x){ return __brev(x); }
FN uint32_t lk(uint32_t x,uint32_t seed){ x+=seed; x^=x*0x6c50b47cu; x^=x*0xb82f1e52u; x^=x*0xc7afe638u; x^=x*0x8d22f6e6u; return x; }
FN uint32_t owen(uint32_t x,uint32_t s){ x=rev(x); x=lk(x,s); return rev(x); }
FN float2 sob(uint32_t i,uint32_t seed){ i=owen(i,seed); uint32_t a=rev(i), b=0, v=1u<<31; for(uint32_t k=i;k;k>>=1,v^=v>>1) if(k&1) b^=v; a=owen(a,pcg(seed^0x1234567)); b=owen(b,pcg(seed^0x7654321)); return f2(u01(a),u01(b)); }
// ---------------- noise
FN uint32_t h3(int x,int y,int z){ return pcg(x+pcg(y+pcg(z))); }
FN float3 grad(uint32_t h){ float z=u01(h)*2-1, a=u01(pcg(h))*6.2831853f, r=sqrtf(fmaxf(0,1-z*z)); return f3(r*cosf(a),r*sinf(a),z); }
FN float gn(float3 p){ float3 i=floor3(p), f=p-i; int x=(int)i.x,y=(int)i.y,z=(int)i.z; float3 u=f*f*f*(f*(f*6.f-f3(15.f))+f3(10.f));
  auto g=[&](int a,int b,int c){ uint32_t h=h3(x+a,y+b,z+c); float3 d=f-f3((float)a,(float)b,(float)c); h&=15; float uu=h<8?d.x:d.y, vv=h<4?d.y:(h==12||h==14?d.x:d.z); return ((h&1)?-uu:uu)+((h&2)?-vv:vv); };
  return lerp(lerp(lerp(g(0,0,0),g(1,0,0),u.x),lerp(g(0,1,0),g(1,1,0),u.x),u.y),lerp(lerp(g(0,0,1),g(1,0,1),u.x),lerp(g(0,1,1),g(1,1,1),u.x),u.y),u.z); }
FN float fbm(float3 p,int o){ float a=.5f,s=0; for(int i=0;i<o;i++){ s+=a*gn(p); p=p*2.03f+f3(1.7f,9.2f,3.1f); a*=.5f; } return s; }
// footprint-limited fbm: w = footprint in p units
FN float fbmw(float3 p,int o,float w){ float a=.5f,s=0; for(int i=0;i<o;i++){ float k=clampf(1.5f-2.f*w,0,1); if(k<=0) break; s+=k*a*gn(p); p=p*2.03f+f3(1.7f,9.2f,3.1f); w*=2.03f; a*=.5f; } return s; }
FN float2 worley(float3 p){ float3 i=floor3(p),f=p-i; float d1=9,d2=9; for(int a=-1;a<2;a++)for(int b=-1;b<2;b++)for(int c=-1;c<2;c++){ uint32_t h=h3((int)i.x+a,(int)i.y+b,(int)i.z+c); float3 q=f3(a+u01(h),b+u01(pcg(h)),c+u01(pcg(h+77)))-f; float d=dot(q,q); if(d<d1){d2=d1;d1=d;} else if(d<d2)d2=d; } return f2(sqrtf(d1),sqrtf(d2)); }
// ---------------- tracing
struct Hit { float t; float3 n; float3 ng; float3 op; float3 on; uint32_t col; uint32_t uid; const Geo* g; float3 tx; float3 ty; float oscale; };
FN void pk(void*p,uint32_t&a,uint32_t&b){ uint64_t u=(uint64_t)p; a=u>>32; b=(uint32_t)u; }
FN void* unpk(uint32_t a,uint32_t b){ return (void*)(((uint64_t)a<<32)|b); }
extern "C" __global__ void __miss__ms(){ ((Hit*)unpk(optixGetPayload_0(),optixGetPayload_1()))->t=-1; }
FN float3 octd(uint32_t e){ float x=((e&0xffff)/65535.f)*2-1, y=((e>>16)/65535.f)*2-1; float3 n=f3(x,y,1-fabsf(x)-fabsf(y)); if(n.z<0){ float ox=n.x; n.x=(1-fabsf(n.y))*(ox>=0?1:-1); n.y=(1-fabsf(ox))*(n.y>=0?1:-1);} return norm(n); }
extern "C" __global__ void __closesthit__ch(){
  Hit* H=(Hit*)unpk(optixGetPayload_0(),optixGetPayload_1()); const Geo* g=(const Geo*)optixGetSbtDataPointer(); uint3 id=g->idx[optixGetPrimitiveIndex()]; float2 b=optixGetTriangleBarycentrics(); float w=1-b.x-b.y;
  float3 a0=g->pos[id.x],a1=g->pos[id.y],a2=g->pos[id.z]; float3 op=a0*w+a1*b.x+a2*b.y; float3 gn_=cross(a1-a0,a2-a0); float3 sn=gn_;
  if(g->nrm) sn=octd(g->nrm[id.x])*w+octd(g->nrm[id.y])*b.x+octd(g->nrm[id.z])*b.y;
  H->t=optixGetRayTmax(); H->op=op; H->on=norm(sn); float3 wn=norm(optixTransformNormalFromObjectToWorldSpace(gn_)); float3 ws=norm(optixTransformNormalFromObjectToWorldSpace(norm(sn))); H->ng=wn; H->n=ws;
  float3 vx=optixTransformVectorFromObjectToWorldSpace(f3(1,0,0)); H->oscale=length(vx); H->tx=vx; H->ty=optixTransformVectorFromObjectToWorldSpace(f3(0,1,0));
  if(g->col){ uint32_t c0=g->col[id.x],c1=g->col[id.y],c2=g->col[id.z]; uint32_t r=0; for(int k=0;k<4;k++){ float v=((c0>>(8*k))&255)*w+((c1>>(8*k))&255)*b.x+((c2>>(8*k))&255)*b.y; r|=((uint32_t)(v+.5f)&255)<<(8*k);} H->col=r; } else H->col=0xffffffffu;
  H->uid=optixGetInstanceId(); H->g=g; }
FN void trace(float3 o,float3 d,float tmin,float tmax,uint32_t mask,Hit&h){ uint32_t a,b; pk(&h,a,b); optixTrace(P.top,o,d,tmin,tmax,0.f,mask,OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,a,b); }
FN bool occl(float3 o,float3 d,float tmin,float tmax){ Hit h; h.t=0; uint32_t a,b; pk(&h,a,b); optixTrace(P.top,o,d,tmin,tmax,0.f,1,OPTIX_RAY_FLAG_DISABLE_ANYHIT|OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT|OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,0,1,0,a,b); return h.t>=0; }
// ---------------- world helpers
FN float3 toM(float3 p){ return f3((float)(p.x*(double)P.S+P.camx),(float)(p.y*(double)P.S+P.camy),(float)(p.z*(double)P.S+P.camz)); }
FN float altitude(float3 m){ float r2=m.x*m.x+m.z*m.z; float y=m.y+P.planetR; return (r2<1e8f)? m.y+r2/(2*P.planetR) : sqrtf(r2+y*y)-P.planetR; }
FN bool boxHit(const BoxO&b,float3 o,float3 d,float sh=1.f){ float3 q=o-b.c; float t0=0,t1=1e30f; float3 ax[3]={b.ax,b.ay,b.az}; float h[3]={b.hx*sh,b.hy*sh,b.hz*sh}; for(int i=0;i<3;i++){ float e=dot(q,ax[i]),f=dot(d,ax[i]); if(fabsf(f)<1e-9f){ if(fabsf(e)>h[i]) return false; continue;} float a=(-h[i]-e)/f,c=(h[i]-e)/f; if(a>c){float t=a;a=c;c=t;} t0=fmaxf(t0,a); t1=fminf(t1,c); if(t0>t1) return false; } return true; }
// analytic shadow of the giants (metres). returns sun visibility.
FN float sunPlane(float3 m){ if(P.shadePlane<0) return 1; float3 a=norm(cross(P.sun,f3(0,1,0))); float3 n=cross(a,P.sun); if(n.y<0)n=-n; float d=dot(n,m)-P.shadePlane; float w=.0006f; float r=sqrtf(m.x*m.x+m.z*m.z)/(P.shadePlane*5.5f+.02f); float lit=smooth(-w,w,d); return fmaxf(lit,smooth(.75f,1.05f,r)); }
FN float sunVisM(float3 m,float sh=1.f){ for(int i=0;i<P.nbox;i++) if(boxHit(P.box[i],m,P.sun,sh)) return 0; // planet
  float3 c=m+f3(0,P.planetR,0); float b=dot(c,P.sun); if(b<0){ float d2=dot(c,c)-b*b; if(d2<(P.planetR-2000.f)*(P.planetR-2000.f)) return 0; } return sunPlane(m); }
// ---------------- atmosphere (metres)
#define BR f3(5.8e-6f,13.0e-6f,30.0e-6f)
#define HR 8500.f
#define BM 6.5e-6f
#define HM 1900.f
#define ATOP 70000.f
FN float phR(float c){ return 3.f/(16*PI)*(1+c*c); }
FN float phM(float c,float g){ float k=1+g*g-2*g*c; return (1-g*g)/(4*PI*k*sqrtf(k)); }
FN float odepth(float y,float mu,float H){ // approximate slant optical depth (chapman-like)
  float x=(P.planetR+fmaxf(y,0))/H; float c=sqrtf(1.5707963f*x); float ch; if(mu>=0) ch=c/((c-1)*mu+1); else { float s=sqrtf(fmaxf(1-mu*mu,1e-6f)); float e=fminf(x*(1-s),40.f); ch=2*c*expf(e)-c/((c-1)*(-mu)+1); if(ch<0||ch>1e6f) ch=1e6f;} return H*expf(-fmaxf(y,0)/H)*ch; }
FN float3 sunTrans(float3 m){ float y=altitude(m); float3 up=norm(m+f3(0,P.planetR,0)); float mu=dot(up,P.sun); return exp3(-(BR*odepth(y,mu,HR)+f3(BM*1.1f*odepth(y,mu,HM)*.45f)))*f3(1.12f,.86f,.56f); }
// ambient (multiple scattering + skylight) colour, per unit air; art-directed
FN float3 msAmb(float y){ return f3(.22f,.34f,.80f)*P.amb; }
FN void air(float3 o,float3 d,float tmax,int n,float jit,float3&L,float3&T){ // o metres
  // clip to shell
  float3 c=o+f3(0,P.planetR,0); float Ra=P.planetR+ATOP; float b=dot(c,d), cc=dot(c,c)-Ra*Ra; float disc=b*b-cc; if(disc<=0) return; float sq=sqrtf(disc); float a0=fmaxf(0,-b-sq), a1=fminf(tmax,-b+sq); if(a1<=a0) return;
  float mu=dot(d,P.sun); float pr=phR(mu), pm=phM(mu,.86f)*.55f+phM(mu,.45f)*.45f; float3 tau=f3(0); float len=a1-a0; float prev=0;
  for(int i=0;i<n;i++){ float x1=(i+1.f)/n; float e1=len*x1*x1; float xj=(i+jit)/n; float ej=len*xj*xj; float dt=e1-prev; float3 m=o+d*(a0+ej); float y=altitude(m); if(y<0)y=0; float dr=expf(-y/HR),dm=expf(-y/HM); float3 ext=BR*dr+f3(BM*1.1f*dm); float3 tt=tau+ext*(dt*.5f); float3 Tr=exp3(-tt)*T;
    float v=sunVisM(m); if(P.ux[26]<0&&v>0){ const BoxO&sb=P.box[0]; float3 cp=f3((float)P.camx,(float)P.camy,(float)P.camz); if(dot(m-sb.c,sb.az)*dot(cp-sb.c,sb.az)>0) v*=1+P.ux[26]; } float3 S=f3(0); if(v>0) S=sunTrans(m)*(P.sunE*v*P.ux[16])*(BR*(dr*pr)+f3(BM*dm*pm))*exp3(f3(-.02f,-.42f,-1.15f)*(P.ux[18]*expf(-y/P.ux[17])*(.35f+.65f*fmaxf(mu,0.f)*fmaxf(mu,0.f))))*(f3(1)+lerp3(f3(1),f3(2.1f,.74f,.15f),P.ux[27])*(P.ux[19]*expf(-(1-mu)*16.f))); S=S+(BR*dr*1.f+f3(BM*dm*.6f))*msAmb(y); if(v>0) S=S+ (BR*dr)*f3(.1f,.2f,.4f)*(P.sunE*.10f*v*P.ux[16]);
    L=L+Tr*S*dt; tau=tau+ext*dt; prev=e1; }
  T=T*exp3(-tau); }
FN float3 stars(float3 d){ float3 L=f3(0); // three size classes on a direction grid
  for(int k=0;k<3;k++){ float g=90.f*(1+k*.9f); float3 q=d*g; float3 i=floor3(q); uint32_t h=h3((int)i.x+k*91,(int)i.y,(int)i.z); if(u01(h)>.022f+.012f*k) continue; float3 c=i+f3(.2f+.6f*u01(pcg(h+1)),.2f+.6f*u01(pcg(h+2)),.2f+.6f*u01(pcg(h+3))); float3 cd=norm(c); float dd=length(d-cd)*g; float m=u01(pcg(h+4)); m=m*m*m*m*1.6f+.06f; float tw=.8f+.2f*sinf(P.time*(3+5*u01(pcg(h+6)))+6.28f*u01(pcg(h+5))); float s=expf(-dd*dd*1500.f/(1+3*m)); float tc=u01(pcg(h+8)); L=L+lerp3(f3(1,.75f,.5f),f3(.6f,.8f,1.2f),tc)*(s*m*tw*8.f);
  }
  float band=dot(d,norm(f3(.3f,.5f,-.8f))); float mw=expf(-band*band*14); float n=fbm(d*3.2f,5)+.5f; float n2=fbm(d*8.f+f3(4),4); float dust=smooth(.0f,.35f,fbm(d*5.f+f3(9),5)+.05f); L=L+lerp3(f3(.25f,.3f,.6f),f3(.7f,.45f,.55f),clampf(n+n2,0,1))*(mw*n*n*.20f*(1-.75f*dust)); return L*P.night*P.ux[13]; }
FN float3 envL(float3 d){ float v=acosf(clampf(d.y,-1,1))/PI, u=atan2f(d.z,d.x)/(2*PI)+.5f; float x=u*P.envw-.5f,y=v*P.envh-.5f; int x0=(int)floorf(x),y0=(int)floorf(y); float fx=x-x0,fy=y-y0; auto g=[&](int a,int b){ a=(a+P.envw)%P.envw; b=b<0?0:(b>=P.envh?P.envh-1:b); float4 c=P.env[b*P.envw+a]; return f3(c.x,c.y,c.z); }; return lerp3(lerp3(g(x0,y0),g(x0+1,y0),fx),lerp3(g(x0,y0+1),g(x0+1,y0+1),fx),fy); }
extern "C" __global__ void __raygen__env(){ uint3 i=optixGetLaunchIndex(); float v=(i.y+.5f)/P.envh*PI,u=((i.x+.5f)/P.envw-.5f)*2*PI; float3 d=f3(sinf(v)*cosf(u),cosf(v),sinf(v)*sinf(u)); float3 o=f3((float)P.camx,(float)P.camy,(float)P.camz); bool dn=d.y<0.0f; float3 dd=dn?norm(f3(d.x,.01f,d.z)):d; float3 L=f3(0),T=f3(1); for(int k=0;k<2;k++){ float3 l=f3(0),t=f3(1); air(o,dd,1e7f,40,.25f+.5f*k,l,t); L=L+l*.5f; T=t; } L=L+f3(.0085f,.0125f,.0260f)*(P.ux[10]*(.35f+.65f*fmaxf(dd.y,0.f))); if(dn) L=L*f3(.10f,.10f,.09f)*(1+d.y*.6f); P.env[i.y*P.envw+i.x]=make_float4(L.x,L.y,L.z,1); }
FN float3 clampL(float3 c,float m){ float l=fmaxf(c.x,fmaxf(c.y,c.z)); if(!(l<1e20f)) return f3(0); return l>m?c*(m/l):c; }
extern "C" __global__ void __raygen__grid(){}
FN float nz(float3 q){ return tex3D<float>(P.noise3,q.x,q.y,q.z); }
#include "mats.h"
#include "media.h"
// ---------------- bsdf
FN void onb(float3 n,float3&t,float3&b){ float s=copysignf(1.f,n.z); float a=-1/(s+n.z); float c=n.x*n.y*a; t=f3(1+s*n.x*n.x*a,s*c,-s*n.x); b=f3(c,s+n.y*n.y*a,-n.y); }
FN float3 cosH(float2 u,float3 n){ float r=sqrtf(u.x),p=2*PI*u.y; float3 t,b; onb(n,t,b); return norm(t*(r*cosf(p))+b*(r*sinf(p))+n*sqrtf(fmaxf(0,1-u.x))); }
FN float D_(float a,float nh){ float a2=a*a,k=nh*nh*(a2-1)+1; return a2/(PI*k*k); }
FN float G1(float a,float nx){ float a2=a*a; return 2*nx/(nx+sqrtf(a2+(1-a2)*nx*nx)); }
FN float3 fres(float3 f0,float c){ float k=1-c; k=fmaxf(k,0); float k2=k*k; return f0+(f3(1)-f0)*(k2*k2*k); }
FN float3 evalB(const Mat&m,float3 wo,float3 wi,float3 n){ float nl=dot(n,wi),nv=dot(n,wo); if(nv<=0) nv=1e-4f; if(nl<=0){ if(m.trans>0) return m.alb*m.tcol*(m.trans*-nl/PI); return f3(0);} float3 f0=lerp3(f3(.04f)*m.spec,m.alb,m.metal); float3 h=norm(wo+wi); float vh=dot(wo,h),nh=dot(n,h); float a=fmaxf(m.rough*m.rough,.002f); float3 F=fres(f0,vh); float3 s=F*(D_(a,nh)*G1(a,nl)*G1(a,nv)/(4*nv)); float3 d=m.alb*((1-m.metal)*(1-m.trans)*nl/PI); d=d*(f3(1)-F); if(m.sheen>0){ float k=1-fmaxf(dot(n,wo),0.f); d=d+m.alb*(m.sheen*k*k*k*nl/PI); } return s+d; }
FN bool sampB(const Mat&m,float3 wo,float3 n,float2 u,float r,float3&wi,float3&w,bool&spec){ float nv=fmaxf(dot(n,wo),1e-4f); float3 f0=lerp3(f3(.04f)*m.spec,m.alb,m.metal); float3 F=fres(f0,nv); float ps=lum(F), pd=lum(m.alb)*(1-m.metal)*(1-m.trans)*(1-ps), pt=lum(m.alb)*m.trans; float sum=ps+pd+pt; if(sum<=1e-5f) return false; ps/=sum;pd/=sum;pt/=sum; ps=clampf(ps,.08f,.92f); float rest=1-ps; float dsum=pd+pt; if(dsum<=0){ps=1;rest=0;} else {pd=pd/dsum*rest;pt=pt/dsum*rest;}
  if(r<ps){ float a=fmaxf(m.rough*m.rough,.002f); float3 t,b; onb(n,t,b); float3 V=f3(dot(wo,t),dot(wo,b),nv); float3 Vh=norm(f3(a*V.x,a*V.y,V.z)); float l2=Vh.x*Vh.x+Vh.y*Vh.y; float3 T1=l2>1e-9f?f3(-Vh.y,Vh.x,0)*(1/sqrtf(l2)):f3(1,0,0); float3 T2=cross(Vh,T1); float rr=sqrtf(u.x),ph=2*PI*u.y; float t1=rr*cosf(ph),t2=rr*sinf(ph); float s=.5f*(1+Vh.z); t2=(1-s)*sqrtf(fmaxf(0,1-t1*t1))+s*t2; float3 Nh=T1*t1+T2*t2+Vh*sqrtf(fmaxf(0,1-t1*t1-t2*t2)); float3 H=norm(f3(a*Nh.x,a*Nh.y,fmaxf(1e-6f,Nh.z))); float3 h=t*H.x+b*H.y+n*H.z; wi=h*(2*dot(wo,h))-wo; float nl=dot(n,wi); if(nl<=0) return false; w=fres(f0,dot(wo,h))*(G1(a,nl)/ps); spec=m.rough<.25f; return true; }
  if(r<ps+pd){ wi=cosH(u,n); w=m.alb*((1-m.metal)*(1-m.trans)/pd)*(f3(1)-F); spec=false; return true; }
  wi=cosH(u,-n); w=m.alb*m.tcol*(m.trans/pt); spec=false; return true; }
FN float3 sunDir(float2 u){ float3 t,b; onb(P.sun,t,b); float r=sqrtf(u.x)*P.sunAng,p=2*PI*u.y; return norm(P.sun+t*(r*cosf(p))+b*(r*sinf(p))); }
// direct light at a surface point
FN float3 direct(const Mat&m,float3 p,float3 ng,float3 n,float3 wo,float eps,Rng&R,int depth){ float3 L=f3(0); float3 X=toM(p);
  if(P.sunE>0){ float v=sunVisM(X,.93f); if(v>0){ float3 wi=sunDir(f2(R.f(),R.f())); float3 f=evalB(m,wo,wi,n); if(P.ux[12]>0) f=f*(P.ux[12]/(P.ux[12]+lum(f))); if(lum(f)>0){ float3 o=p+ng*(dot(ng,wi)>0?eps:-eps); if(!occl(o,wi,eps,1e16f)) L=L+f*sunTrans(X)*(P.sunE*v*cloudShadow(X)); } } }
  // pips: RIS over discs
  if(P.ndiscs>0){ int M=depth==0?8:3; float ws=0; int pick=-1; float3 pp,pf; float pw=0; for(int k=0;k<M;k++){ int i=min((int)(R.f()*P.ndiscs),P.ndiscs-1); const Disc&D=P.discs[i]; float3 t,b; onb(D.n,t,b); float r=sqrtf(R.f())*D.r,a=6.2831853f*R.f(); float3 q=D.p+t*(r*cosf(a))+b*(r*sinf(a)); float3 d=q-p; float d2=dot(d,d); float dl=sqrtf(d2); d=d/dl; float cl=-dot(d,D.n); if(cl<=0) continue; float3 c=evalB(m,wo,d,n)*D.e*(cl*PI*D.r*D.r/fmaxf(d2,D.r*D.r*.05f)); float w=lum(c); if(!(w>0)) continue; ws+=w; if(R.f()*ws<w){ pick=i; pp=q; pf=c; pw=w; } }
    if(pick>=0){ float3 d=pp-p; float dl=length(d); d=d/dl; float3 o=p+ng*(dot(ng,d)>0?eps:-eps); if(!occl(o,d,eps,dl*.998f)) L=L+pf*(ws/(pw*M)*P.ndiscs); } }
  // lamps: log-polar grid, RIS in a 3x3 neighbourhood
  if(P.nlamps>0){ float r=sqrtf(X.x*X.x+X.z*X.z)+1e-6f; float rho=(logf(r)-P.rho0)/P.drho; float az=atan2f(X.z,X.x)/(2*PI)*P.naz; int ir=(int)floorf(rho-R.f()),ia=(int)floorf(az-R.f()); // stochastic 1-cell blur: evaluate 2x2 block
    int cs[4],cn[4],tot=0; for(int k=0;k<4;k++){ int a=ir+(k&1)-0,b=ia+(k>>1)-0; a-=0; if(a<0||a>=P.nrho){cs[k]=0;cn[k]=0;continue;} b=((b%P.naz)+P.naz)%P.naz; uint2 c=P.cells[a*P.naz+b]; cs[k]=c.x; cn[k]=c.y; tot+=c.y; }
    if(tot>0){ int M=depth==0?10:4; float ws=0,pw=0; bool have=false; float3 pd=f3(0),pf=f3(0); float pdl=0; for(int k=0;k<M;k++){ int j=min((int)(R.f()*tot),tot-1); int c=0; while(j>=cn[c]){ j-=cn[c]; c++; } const Lamp&Q=P.lamps[cs[c]+j]; float3 c0=f3((float)((Q.p.x-P.camx)/P.S),(float)((Q.p.y-P.camy)/P.S),(float)((Q.p.z-P.camz)/P.S)); float rr=Q.r/P.S; float3 d=c0-p; float d2=dot(d,d); if(d2<rr*rr*1.02f) d2=rr*rr*1.02f; float dl=sqrtf(d2); d=d/dl; float3 t,b; onb(d,t,b); float q=sqrtf(R.f())*rr*.9f,a=6.2831853f*R.f(); float3 tp=c0+t*(q*cosf(a))+b*(q*sinf(a)); float3 dd=tp-p; float dl2=length(dd); dd=dd/dl2; float3 f=evalB(m,wo,dd,n)*Q.e*(PI*rr*rr/d2); float w=lum(f); if(!(w>0)) continue; ws+=w; if(R.f()*ws<w){ have=true; pd=dd; pdl=dl2-rr; pf=f; pw=w; } }
      if(have&&pdl>0){ float3 o=p+ng*(dot(ng,pd)>0?eps:-eps); if(!occl(o,pd,eps,pdl*.995f)) L=L+pf*(ws/(pw*M)*tot)*P.ux[0]; } } }
  return L; }
extern "C" __global__ void __raygen__main(){
  uint3 li=optixGetLaunchIndex(); li.x+=(int)P.ux[29]; li.y+=(int)P.ux[30]; uint32_t pix=li.y*P.width+li.x; uint32_t ps=pcg(pix+pcg(P.ux[31]>0?0:77)); float3 Ls=f3(0),As=f3(0),Ns=f3(0); float Zs=0,L2=0; float asp=1; float pixA=2*P.fovx/P.width;
  for(int s=0;s<P.spp;s++){ uint32_t si=P.sample0+s; Rng R; R.s=pcg(pix^pcg(si*7919u+P.frame*104729u)); uint32_t fs=ps^pcg(P.frame*31337u);
    float2 u0=sob(si,fs), u1=sob(si,pcg(fs+1)); // gaussian-ish filter: tent
    float jx=u0.x<.5f?sqrtf(2*u0.x)-1:1-sqrtf(2-2*u0.x), jy=u0.y<.5f?sqrtf(2*u0.y)-1:1-sqrtf(2-2*u0.y); jx*=.85f; jy*=.85f;
    float sx=((li.x+.5f+jx)/P.width*2-1)*P.fovx, sy=(1-(li.y+.5f+jy)/P.height*2)*P.fovy; float mt=fmodf(u01(pcg(ps+P.frame*911u))+(si+.5f)*.6180339887f,1.f)-.5f; float3 CX=P.cx+P.mx*mt,CY=P.cy+P.my*mt,CZ=P.cz+P.mz*mt; float3 d=norm(CX*sx+CY*sy+CZ); float3 o=P.mp*mt;
    float3 fp0=f3(0); if(P.lens>0){ float r=sqrtf(u1.x)*P.lens,a=2*PI*u1.y; float3 fp=d*(P.focus/dot(d,CZ)); fp0=fp; float3 lo=CX*(r*cosf(a))+CY*(r*sinf(a)); d=norm(fp-lo); o=o+lo; }
    float3 L=f3(0),T=f3(1); bool spec=true; float cone=pixA; float dist=0; bool prim=true; bool gotAux=false; float3 alb=f3(0),nor=f3(0); float z=0; int dmax=P.maxd;
    for(int dep=0;dep<dmax;dep++){ Hit h; h.t=-1; trace(o,d,dep==0?1e-5f:0.f,1e16f,255,h); bool miss=h.t<0; float t=miss?1e16f:h.t;
      // participating media on the camera segment (and after mirror-like bounces)
      if(dep==0||(spec&&dep<5)){ media(o,d,t,miss,R,L,T,prim?0:dep); }
      if(miss){ float3 sk; if(dep==0||spec){ sk=f3(0); if(dep>0){ sk=envL(d); } float3 st; if(dep==0&&P.lens>0){ st=f3(0); for(int k=0;k<40;k++){ float r=sqrtf((k+R.f())/40.f)*P.lens,a=2*PI*fmodf(u1.y+k*.6180339887f,1.f); st=st+stars(norm(fp0-(CX*(r*cosf(a))+CY*(r*sinf(a)))))*(1.f/40); } } else st=stars(d); float sl=lum(L)*P.exposure; sk=sk+st*expf(-6.f*sl); float cs=dot(d,P.sun); if(cs>cosf(P.sunAng*1.0f)){ sk=sk+f3(1.f,.86f,.62f)*P.ux[2]; } else if(P.ux[25]>0&&cs>.5f){ float an=acosf(fminf(cs,1.f))/P.sunAng; float3 t1=norm(cross(P.sun,f3(0,1,0))),t2=cross(t1,P.sun); float px=dot(d,t1),py=dot(d,t2); float il=1.f/fmaxf(sqrtf(px*px+py*py),1e-6f); float3 ph=f3(px*il,py*il,0); float st=fbm(ph*2.3f+f3(3,1,an*.035f+P.time*.01f),5); float fine=fbm(ph*9.f+f3(0,0,an*.05f),4); float w=clampf(1.f+2.1f*st+1.0f*fine,.12f,3.f); float I=powf(an,-1.55f+.25f*st)*w; sk=sk+lerp3(f3(1.f,.80f,.55f),f3(.62f,.74f,1.f),clampf(an/22.f,0,1))*(I*P.ux[25]); } L=L+T*sk; } else L=L+clampL(T*envL(d),P.clampv); if(!gotAux){ nor=-d; alb=f3(1); z=1e9f; gotAux=true; } break; }
      dist+=t; float foot=cone*dist; float3 p=o+d*t; float3 ng=h.ng,n=h.n; float3 wo=-d; bool back=dot(ng,wo)<0; if(back) ng=-ng; if(dot(n,ng)<0) n=-n; if(dot(n,wo)<.01f) n=norm(n+wo*(.01f-dot(n,wo)+.02f));
      float eps=fmaxf(2e-5f*(length(p)+t),1e-6f);
      Mat m; getMat(h,p,wo,n,ng,foot,back,m,R,dep); if(m.alpha<1&&R.f()>m.alpha){ L=L+T*m.emi*.0f; o=p+d*eps*4.f; if(dmax<P.maxd+8) dmax++; continue; } n=m.n; if(dot(n,wo)<.01f) n=norm(n+wo*(.03f-dot(n,wo)));
      if(!gotAux&&(m.type==0||dep>0)){ gotAux=true; alb=m.alb*(1-m.metal*.5f); nor=n; z=dist; float e=lum(m.emi); if(e>0) alb=lerp3(alb,m.emi/(1+lum(m.emi)),clampf(e,0,1)); }
      if(lum(m.emi)>0&&(spec||m.emiAll)) L=L+(dep==0?T*m.emi:clampL(T*m.emi,P.clampv*4));
      if(m.type==1){ // dielectric (dew, glass, wings)
        float eta=back?m.ior:1/m.ior; float c=fminf(1.f,dot(wo,n)); float k=1-eta*eta*(1-c*c); float F=1; if(k>0){ float ct=sqrtf(k); float r0=back? (m.ior*c-ct)/(m.ior*c+ct):(c-m.ior*ct)/(c+m.ior*ct); float r1=back?(c-m.ior*ct)/(c+m.ior*ct):(m.ior*c-ct)/(m.ior*c+ct); F=.5f*(r0*r0+r1*r1);} if(R.f()<F){ d=n*(2*c)-wo; o=p+ng*eps; prim=false; } else { if(!m.thin) prim=false; if(m.thin){ d=d; o=p-ng*eps; T=T*m.alb; } else { d=norm(d*eta+n*(eta*c-sqrtf(k))); o=p-ng*eps; T=T*m.alb; } } spec=true; if(dmax<P.maxd+4) dmax++; continue; }
      float3 Ld=direct(m,p,ng,n,wo,eps,R,dep); L=L+(dep==0?clampL(T*Ld,P.clampv*20):clampL(T*Ld,P.clampv));
      if(dep==dmax-1) break;
      prim=false; float3 wi,w; bool sp; if(!sampB(m,wo,n,f2(R.f(),R.f()),R.f(),wi,w,sp)) break; T=T*w; float g=dot(ng,wi); bool tr=dot(n,wi)<0; if(!tr&&g<=0) break; o=p+ng*(g>0?eps:-eps); d=wi; spec=sp; if(!sp) cone=fmaxf(cone,.05f);
      if(dep>0){ float q=clampf(fmaxf(T.x,fmaxf(T.y,T.z)),.05f,1); if(R.f()>q) break; T=T/q; }
    }
    if(!(L.x<1e20f&&L.y<1e20f&&L.z<1e20f)) L=f3(0); if(L.x<0)L.x=0; if(L.y<0)L.y=0; if(L.z<0)L.z=0; Ls=Ls+L; As=As+alb; Ns=Ns+nor; Zs+=z; float l=lum(L)*P.exposure; l=l/(1+l); L2+=l*l; P.aux[pix].y+=l; }
  float4&a=P.accum[pix]; a.x+=Ls.x;a.y+=Ls.y;a.z+=Ls.z;a.w+=P.spp; float4&b=P.albedo[pix]; b.x+=As.x;b.y+=As.y;b.z+=As.z;b.w+=P.spp; float4&c=P.normal[pix]; c.x+=Ns.x;c.y+=Ns.y;c.z+=Ns.z;c.w+=Zs; P.aux[pix].x+=L2; }
