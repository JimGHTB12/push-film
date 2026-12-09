#pragma once
#include <optix.h>
#include <cuda_runtime.h>
#include <stdint.h>
struct Geo { float3* pos; uint3* idx; uint32_t* nrm; uint32_t* col; int32_t mat; int32_t flags; float scale; float p0; };
// lamp: position in metres relative to the similarity origin (float is fine: relative precision 1e-7 r)
struct Lamp { float3 p; float r; float3 e; float flick; };        // sphere light: radius r (m), radiance e
struct Disc { float3 p; float r; float3 n; float one; float3 e; float pad; }; // render-space disc lights (pips), rebuilt per subframe
struct DomP { float lit; float h; int style; int top; int bot; float age; float seed; float wet; };
struct BoxO { float3 c; float pad0; float3 ax; float hx; float3 ay; float hy; float3 az; float hz; }; // metres, occluders for atmosphere
struct Puff { float3 c; float R; float H; float dens; float age; float seed; float3 tint; float ring; }; // render space
struct Params {
  float4* accum; float4* albedo; float4* normal; float4* aux;   // HDR sums
  float4* env; int envw, envh; int width, height;
  int spp; int sample0; int frame; int maxd;
  OptixTraversableHandle top;
  float3 cx; float fovx;   // camera basis, render space, camera at origin
  float3 cy; float fovy;
  float3 cz; float focus;
  float lens; float S; float time; float exposure;
  double camx, camy, camz;               // metres
  float3 sun; float sunE; 
  float sunAng; float night; float fogS; float fogH;
  float3 fogC; float shadePlane;         // metres of shadow-edge height above origin along shadow normal (dive); <0 = off
  float planetR; float amb; float clampv; float cloud;
  float seaY; float kappa; float lns; float logh0;
  Disc* discs; int ndiscs; int nbox;
  Lamp* lamps; uint2* cells; int nrho, naz;   // log-polar lamp grid
  float rho0, drho; int nlamps; int mode;
  DomP* dom; BoxO box[6];
  Puff puff[16]; int npuff; int dbg; float bloomflare; float wallT;
  cudaTextureObject_t noise3; cudaTextureObject_t cloud3;
  float ux[32]; float3 mp; float3 mx; float3 my; float3 mz;
};
