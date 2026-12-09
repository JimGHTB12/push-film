// object space: x forward (front face at 0, back at -.16), y up 0..1, z width -.25..25 ; units of h
struct DSty { float3 a; float3 b; float rough; float spec; float metal; float nf; float bump; };
FN void dominoMat(const Hit&h,float3 p,float3 wo,float fo,float foot,Mat&m,Rng&R,int dep){
  int id=h.uid&0xff; const DomP&D=P.dom[id]; float3 q=h.op; float hm=D.h; int st=D.style; float3 sd=f3(D.seed*17.3f,D.seed*5.1f,D.seed*9.7f); float3 alb; float A=ca(h.col); // A: cavity/ao from mesh
  float rough=.5f; m.spec=1;
  float big=fbmw(q*3.f+sd,6,fo*3); 
  if(st==0){ float g=fbmw(f3(q.x*30,q.y*3,q.z*30)+sd,5,fo*30); alb=lerp3(f3(.80f,.72f,.56f),f3(.62f,.48f,.30f),clampf(.35f+g*1.4f+big*.5f,0,1)); rough=.22f+.2f*fabsf(g); } // ivory/bone
  else if(st==1){ float w=sinf((q.z*22+big*6+fbmw(q*f3(14,1.5f,14)+sd,4,fo*14)*5)*3.0f); float g=fbmw(f3(q.x*90,q.y*5,q.z*90)+sd,4,fo*90); alb=lerp3(f3(.30f,.15f,.065f),f3(.52f,.30f,.14f),clampf(.5f+.35f*w+g*.8f,0,1)); rough=.42f+.2f*g; } // wood
  else if(st==2){ float2 w=worley(q*9.f+sd); float v=fbmw(q*6+f3(big*2)+sd,7,fo*6); float vein=expf(-fabsf(v)*38); alb=lerp3(f3(.36f,.37f,.40f),f3(.22f,.23f,.27f),clampf(.5f+big*1.5f,0,1)); alb=lerp3(alb,f3(.75f,.72f,.66f),vein*.8f); rough=.35f; } // veined stone
  else if(st==3){ // coursed masonry: blocks ~ fixed count
    float u=fabsf(h.on.x)>.5f?q.z:q.x; float cy=q.y*64; float row=floorf(cy); float cx=u*40+(((int)row&1)?.5f:0); float col=floorf(cx); uint32_t bh=h3((int)row,(int)col,(int)(D.seed*99)); float ex=fminf(fractf(cx),1-fractf(cx)),ey=fminf(fractf(cy),1-fractf(cy)); float aa=fo*64; float mort=aa<.5f?1-smooth(.03f,.09f+aa*.5f,fminf(ex,ey)):.15f; alb=lerp3(f3(.44f,.38f,.30f),f3(.30f,.27f,.24f),u01(bh)); alb=alb*(1+1.0f*fbmw(q*60+sd,6,fo*60)); alb=lerp3(alb,f3(.10f,.09f,.08f),mort*.8f); rough=.85f; }
  else { // cliff / strata
    float s=q.y*26+big*5+fbmw(q*12+sd,6,fo*12)*2.5f; float b=gn(f3(s*.8f,D.seed*7,0))*.6f+gn(f3(s*2.7f,3,D.seed))*.4f; alb=lerp3(f3(.27f,.235f,.22f),f3(.40f,.36f,.33f),clampf(.5f+b*1.2f,0,1)); if(st==5) alb=lerp3(f3(.20f,.21f,.25f),f3(.33f,.34f,.38f),clampf(.5f+b*1.2f,0,1)); if(st==6) alb=f3(.10f,.095f,.095f)*(1+b); float crk=fbmw(f3(q.x*30,q.y*7,q.z*30)+sd,7,fo*30); alb=alb*(1+.9f*fbmw(q*70+sd,7,fo*70))*(1-.65f*smooth(.10f,.0f,fabsf(crk)))*(1+.5f*fbmw(f3(q.x*90,q.y*4,q.z*90)+sd,5,fo*90)); rough=.9f; if(st==6) rough=.55f; }
  // moss creeping from below and on ledges; snow above
  if(D.wet>0&&st>=2&&st<6){ float ms=smooth(.0f,.28f,fbmw(q*8+sd,6,fo*8)+D.wet*.42f-q.y*.75f+h.on.y*.25f); alb=lerp3(alb,f3(.045f,.085f,.030f)*(1+fbmw(q*130,4,fo*130)),ms*.92f); rough=lerp(rough,.95f,ms); }
  float alt=q.y*hm; if(hm>1500&&alt<9500){ float sn=smooth(9500.f,6500.f,alt+2000.f*fbmw(q*9+sd,4,fo*9))*smooth(.0f,.25f,(alt-3000.f)/3200.f+fbmw(f3(q.x,q.y*2.6f,q.z)*60+sd,8,fo*60)*1.5f+h.on.y*1.2f+(h.on.y>.5f?.6f:0)-.1f); alb=lerp3(alb,f3(.74f,.79f,.88f),sn*(st==6?.35f:.9f)); rough=lerp(rough,.6f,sn); }
  if(dep==0){ float f=st<2?70.f:(st==2?40.f:90.f); float amp=st<2?.05f:(st==2?.08f:.45f); float3 q2=q*f; float3 N=m.n; float3 on=h.on; // bump in object space then rotate: approximate by using world normal with object-space tangents
    float3 t,b; onb0(on,t,b); float e=.05f+fo*f; auto H=[&](float3 x){ return fbmw(x+sd,6,fo*f); }; float h0=H(q2),h1=H(q2+t*e),h2=H(q2+b*e); float3 dn=(t*(h1-h0)+b*(h2-h0))*(amp/e); float3 Nn=m.n; float3 X=norm(h.tx),Y=norm(h.ty),Z=cross(X,Y); m.n=norm(Nn-(X*dn.x+Y*dn.y+Z*dn.z)); }
  // faces: groove + pips
  bool front=h.on.x>.6f, bk=h.on.x<-.6f; float3 emi=f3(0); if(front||bk){ float half=q.y>.5f?1.f:0.f; float2 c=f2(q.z,q.y-(half>0?.75f:.25f)); int np=half>0?D.top:D.bot; float d; pipMask(c,np,d); float rp=.052f; float aa=fo*1.2f; float in=smooth(rp+aa*.5f+.001f,rp-aa*.5f-.001f,d); float rim=smooth(.012f,.0f,fabsf(d-rp)); float gr=(D.top+D.bot)>0?smooth(.0045f+aa,.0025f,fabsf(q.y-.5f))*(fabsf(q.z)<.19f?1:0):0; alb=lerp3(alb,alb*.18f,fmaxf(gr,rim*.7f)); 
    if(in>0){ float3 gold=f3(1.0f,.56f,.15f); float lit=D.lit; float cell=1; if(hm>25){ // a pip big enough to hold rooms: ring of panes
        float s=18+fminf(hm*.06f,60.f); float2 w=f2(c.x*s*2,c.y*s*2); float fx=fminf(fractf(w.x),1-fractf(w.x)),fy=fminf(fractf(w.y),1-fractf(w.y)); float af=fo*s*2; cell=af<.4f?(smooth(.04f,.12f,fminf(fx,fy))*.85f+.15f):.75f; uint32_t wh=h3((int)floorf(w.x),(int)floorf(w.y),3); if(af<.6f) cell*=.65f+.7f*u01(wh); }
      float edge=1-.35f*(d/rp)*(d/rp); emi=gold*(in*edge*cell*(P.ux[11]*lit+P.ux[9])); alb=lerp3(alb,f3(.05f,.04f,.03f),in); rough=lerp(rough,.15f,in); } }
  if(st==6&&D.lit>0&&P.ux[28]>0){ // the push, arriving: light splits the slab from its foot to its crown. lit = how far it has climbed
    float y=q.y, tr=.045f*sinf(y*9.f+.6f)+.16f*gn(f3(y*4.3f,2.7f,9.1f))+.05f*gn(f3(y*17.f,5.7f,1.1f)); float3 w=q+f3(fbmw(q*9+sd,4,fo*9),fbmw(q*9+sd+f3(7,3,1),4,fo*9),fbmw(q*9+sd+f3(1,9,4),4,fo*9))*.085f;
    float dz=fabsf(q.z-tr), a=y+1.15f*dz+.10f*gn(q*11.f+sd), g=D.lit-a; if(g>0){ float gr=clampf(g*2.2f,0,1); float2 c1=worley(w*f3(6.5f,5.2f,6.5f)+sd), c2=worley(w*f3(17.f,13.f,17.f)+sd); float e1=c1.y-c1.x, e2=c2.y-c2.x, e0=fabsf(q.z-tr-.6f*(w.z-q.z))*7.f;
      auto L=[&](float e,float wd,float f){ float aa=fo*f; float ww=wd*(.35f+.65f*gr)+aa*.6f; float v=expf(-(e/ww)*(e/ww)); return v*(wd*(.35f+.65f*gr)/ww); };
      float I=2.4f*L(e0,.038f,7.f)*(y<D.lit?1:0)+1.35f*L(e1,.027f,6.f)+.42f*L(e2,.030f,16.f)*smooth(.0f,.35f,g-.5f*dz)+.035f*expf(-e1*11.f)*gr; float hot=expf(-g*7.f); I*=(.62f+2.2f*hot)*(.18f+1.15f*smooth(-.30f,.38f,gn(q*4.1f+sd)));
      emi=emi+f3(1.f,.55f,.15f)*(I*P.ux[28]*P.ux[11]); } }
  alb=alb*D.age; m.alb=f3(clampf(alb.x,0,.95f),clampf(alb.y,0,.95f),clampf(alb.z,0,.95f)); m.rough=clampf(rough,.05f,1); m.emi=emi; }
