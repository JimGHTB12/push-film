#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fstream>
#include <string>
#include "shared.h"
#define CU(x) do{ cudaError_t e_=(x); if(e_!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); exit(1);} }while(0)
#define OX(x) do{ OptixResult e_=(x); if(e_!=OPTIX_SUCCESS){ fprintf(stderr,"OPTIX %s:%d %s\n",__FILE__,__LINE__,optixGetErrorName(e_)); exit(1);} }while(0)
static OptixDeviceContext ctx; static CUstream stream; static OptixModule mod; static OptixPipeline pipe=0;
static OptixProgramGroup pgRG[3], pgMS, pgHG; static OptixShaderBindingTable sbt[3];
struct Acc { OptixTraversableHandle h; CUdeviceptr buf; size_t bytes; };
static std::vector<Acc> gas, ias; static std::vector<Geo> geos;
static size_t totalBytes=0; 
struct __attribute__((aligned(OPTIX_SBT_RECORD_ALIGNMENT))) RecG { char h[OPTIX_SBT_RECORD_HEADER_SIZE]; Geo d; };
struct __attribute__((aligned(OPTIX_SBT_RECORD_ALIGNMENT))) Rec0 { char h[OPTIX_SBT_RECORD_HEADER_SIZE]; int d; };
static Params P; static CUdeviceptr dP; static bool sbtDirty=true;
static CUdeviceptr up(const void*p,size_t n){ void*d; CU(cudaMalloc(&d,n)); CU(cudaMemcpy(d,p,n,cudaMemcpyHostToDevice)); totalBytes+=n; return (CUdeviceptr)d; }
static void logcb(unsigned l,const char*t,const char*m,void*){ if(l<=2) fprintf(stderr,"[optix %u][%s] %s\n",l,t,m); }
extern "C" {
size_t rt_bytes(){ return totalBytes; }
int rt_params_size(){ return sizeof(Params); }
Params* rt_params(){ return &P; }
void rt_init(){
  cudaFree(0); OX(optixInit()); OptixDeviceContextOptions o={}; o.logCallbackFunction=logcb; o.logCallbackLevel=3;
  OX(optixDeviceContextCreate(0,&o,&ctx)); cudaStream_t s; CU(cudaStreamCreate(&s)); stream=s; void*d; CU(cudaMalloc(&d,sizeof(Params))); dP=(CUdeviceptr)d; memset(&P,0,sizeof P);
}
void rt_pipeline(const char* ir){
  if(pipe){ optixPipelineDestroy(pipe); optixModuleDestroy(mod); for(int i=0;i<3;i++)optixProgramGroupDestroy(pgRG[i]); optixProgramGroupDestroy(pgMS); optixProgramGroupDestroy(pgHG); }
  std::ifstream f(ir,std::ios::binary); std::string src((std::istreambuf_iterator<char>(f)),{}); if(src.empty()){fprintf(stderr,"no ir\n"); exit(1);} 
  OptixModuleCompileOptions mo={}; mo.optLevel=OPTIX_COMPILE_OPTIMIZATION_LEVEL_3; mo.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE;
  OptixPipelineCompileOptions po={}; po.usesMotionBlur=false; po.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY; po.numPayloadValues=2; po.numAttributeValues=2; po.pipelineLaunchParamsVariableName="P"; po.usesPrimitiveTypeFlags=OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
  char log[8192]; size_t ls=sizeof log; OptixResult r=optixModuleCreate(ctx,&mo,&po,src.data(),src.size(),log,&ls,&mod); if(r){ fprintf(stderr,"%s\n",log); exit(1);} 
  const char* rgn[3]={"__raygen__main","__raygen__env","__raygen__grid"}; OptixProgramGroupOptions go={};
  for(int i=0;i<3;i++){ OptixProgramGroupDesc d={}; d.kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d.raygen.module=mod; d.raygen.entryFunctionName=rgn[i]; OX(optixProgramGroupCreate(ctx,&d,1,&go,0,0,&pgRG[i])); }
  { OptixProgramGroupDesc d={}; d.kind=OPTIX_PROGRAM_GROUP_KIND_MISS; d.miss.module=mod; d.miss.entryFunctionName="__miss__ms"; OX(optixProgramGroupCreate(ctx,&d,1,&go,0,0,&pgMS)); }
  { OptixProgramGroupDesc d={}; d.kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP; d.hitgroup.moduleCH=mod; d.hitgroup.entryFunctionNameCH="__closesthit__ch"; OX(optixProgramGroupCreate(ctx,&d,1,&go,0,0,&pgHG)); }
  OptixProgramGroup all[5]={pgRG[0],pgRG[1],pgRG[2],pgMS,pgHG}; OptixPipelineLinkOptions lo={}; lo.maxTraceDepth=1; OX(optixPipelineCreate(ctx,&po,&lo,all,5,0,0,&pipe));
  OptixStackSizes ss={}; for(auto g:all) OX(optixUtilAccumulateStackSizes(g,&ss,pipe)); unsigned a,b,c; OX(optixUtilComputeStackSizes(&ss,1,0,0,&a,&b,&c)); OX(optixPipelineSetStackSize(pipe,a,b,c,5)); sbtDirty=true;
}
static void build(OptixBuildInput&bi,bool compact,bool fast,Acc&out){
  OptixAccelBuildOptions ao={}; ao.buildFlags=(compact?OPTIX_BUILD_FLAG_ALLOW_COMPACTION:0)|(fast?OPTIX_BUILD_FLAG_PREFER_FAST_TRACE:0); ao.operation=OPTIX_BUILD_OPERATION_BUILD;
  OptixAccelBufferSizes sz; OX(optixAccelComputeMemoryUsage(ctx,&ao,&bi,1,&sz)); void*tmp,*o; CU(cudaMalloc(&tmp,sz.tempSizeInBytes)); CU(cudaMalloc(&o,sz.outputSizeInBytes));
  void* cs; CU(cudaMalloc(&cs,8)); OptixAccelEmitDesc ed={}; ed.type=OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; ed.result=(CUdeviceptr)cs;
  OX(optixAccelBuild(ctx,stream,&ao,&bi,1,(CUdeviceptr)tmp,sz.tempSizeInBytes,(CUdeviceptr)o,sz.outputSizeInBytes,&out.h,compact?&ed:0,compact?1:0)); CU(cudaStreamSynchronize(stream)); CU(cudaFree(tmp)); out.buf=(CUdeviceptr)o; out.bytes=sz.outputSizeInBytes;
  if(compact){ size_t c; CU(cudaMemcpy(&c,cs,8,cudaMemcpyDeviceToHost)); if(c<sz.outputSizeInBytes){ void*n; CU(cudaMalloc(&n,c)); OX(optixAccelCompact(ctx,stream,out.h,(CUdeviceptr)n,c,&out.h)); CU(cudaStreamSynchronize(stream)); CU(cudaFree(o)); out.buf=(CUdeviceptr)n; out.bytes=c; } }
  CU(cudaFree(cs)); totalBytes+=out.bytes;
}
// all arrays host pointers. nrm/col may be null.
int rt_mesh(const float*v,int nv,const uint32_t*ix,int nt,const uint32_t*nrm,const uint32_t*col,int mat,int flags,float scale,float p0){
  Geo g={}; g.pos=(float3*)up(v,12ull*nv); g.idx=(uint3*)up(ix,12ull*nt); if(nrm) g.nrm=(uint32_t*)up(nrm,4ull*nv); if(col) g.col=(uint32_t*)up(col,4ull*nv); g.mat=mat; g.flags=flags; g.scale=scale; g.p0=p0;
  OptixBuildInput bi={}; bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES; CUdeviceptr vb=(CUdeviceptr)g.pos; auto&t=bi.triangleArray; t.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3; t.numVertices=nv; t.vertexBuffers=&vb; t.indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3; t.numIndexTriplets=nt; t.indexBuffer=(CUdeviceptr)g.idx; unsigned fl=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; t.flags=&fl; t.numSbtRecords=1;
  Acc a; build(bi,true,true,a); gas.push_back(a); geos.push_back(g); sbtDirty=true; return (int)gas.size()-1;
}
void rt_geo_set(int id,int mat,int flags,float scale,float p0){ geos[id].mat=mat; geos[id].flags=flags; geos[id].scale=scale; geos[id].p0=p0; sbtDirty=true; }
struct Inst { float xf[12]; int kind; int id; uint32_t uid; uint32_t mask; };
static void fillInst(const Inst*in,int n,std::vector<OptixInstance>&v){ v.resize(n);
  #pragma omp parallel for
  for(int i=0;i<n;i++){ OptixInstance&o=v[i]; memcpy(o.transform,in[i].xf,48); o.instanceId=in[i].uid&0xfffffff; o.visibilityMask=in[i].mask?in[i].mask:255; o.flags=OPTIX_INSTANCE_FLAG_NONE; if(in[i].kind==0){ o.sbtOffset=in[i].id; o.traversableHandle=gas[in[i].id].h; } else { o.sbtOffset=0; o.traversableHandle=ias[in[i].id].h; } } }
int rt_group(const Inst*in,int n){ std::vector<OptixInstance> v; fillInst(in,n,v); void*d; CU(cudaMalloc(&d,sizeof(OptixInstance)*(size_t)n)); CU(cudaMemcpy(d,v.data(),sizeof(OptixInstance)*(size_t)n,cudaMemcpyHostToDevice));
  OptixBuildInput bi={}; bi.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES; bi.instanceArray.instances=(CUdeviceptr)d; bi.instanceArray.numInstances=n; Acc a; build(bi,true,true,a); CU(cudaFree(d)); ias.push_back(a); return (int)ias.size()-1; }
// dynamic top: rebuilt in place. double-buffer not needed (sync launches)
static void* topInst=0,*topTmp=0,*topOut=0; static size_t capI=0,capT=0,capO=0;
static void ensure(void*&p,size_t&cap,size_t n){ if(n>cap){ if(p)CU(cudaFree(p)); cap=n*3/2+1024; CU(cudaMalloc(&p,cap)); } }
void rt_top(const Inst*in,int n){ std::vector<OptixInstance> v; fillInst(in,n,v); ensure(topInst,capI,sizeof(OptixInstance)*(size_t)n); CU(cudaMemcpy(topInst,v.data(),sizeof(OptixInstance)*(size_t)n,cudaMemcpyHostToDevice));
  OptixBuildInput bi={}; bi.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES; bi.instanceArray.instances=(CUdeviceptr)topInst; bi.instanceArray.numInstances=n; OptixAccelBuildOptions ao={}; ao.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE; ao.operation=OPTIX_BUILD_OPERATION_BUILD; OptixAccelBufferSizes sz; OX(optixAccelComputeMemoryUsage(ctx,&ao,&bi,1,&sz)); ensure(topTmp,capT,sz.tempSizeInBytes); ensure(topOut,capO,sz.outputSizeInBytes);
  OX(optixAccelBuild(ctx,stream,&ao,&bi,1,(CUdeviceptr)topTmp,sz.tempSizeInBytes,(CUdeviceptr)topOut,sz.outputSizeInBytes,&P.top,0,0)); CU(cudaStreamSynchronize(stream)); }
static void mkSBT(){ if(!sbtDirty) return; sbtDirty=false; static CUdeviceptr old[5]={0,0,0,0,0}; for(int i=0;i<5;i++) if(old[i]){cudaFree((void*)old[i]);}
  Rec0 ms={}; OX(optixSbtRecordPackHeader(pgMS,&ms)); old[3]=up(&ms,sizeof ms); size_t n=geos.size(); std::vector<RecG> hg(n?n:1); for(size_t i=0;i<hg.size();i++){ OX(optixSbtRecordPackHeader(pgHG,&hg[i])); if(i<n) hg[i].d=geos[i]; } old[4]=up(hg.data(),sizeof(RecG)*hg.size());
  for(int i=0;i<3;i++){ Rec0 r={}; OX(optixSbtRecordPackHeader(pgRG[i],&r)); old[i]=up(&r,sizeof r); sbt[i]={}; sbt[i].raygenRecord=old[i]; sbt[i].missRecordBase=old[3]; sbt[i].missRecordStrideInBytes=sizeof(Rec0); sbt[i].missRecordCount=1; sbt[i].hitgroupRecordBase=old[4]; sbt[i].hitgroupRecordStrideInBytes=sizeof(RecG); sbt[i].hitgroupRecordCount=hg.size(); } }
void rt_launch(int which,int w,int h){ mkSBT(); CU(cudaMemcpy((void*)dP,&P,sizeof P,cudaMemcpyHostToDevice)); OX(optixLaunch(pipe,stream,dP,sizeof(Params),&sbt[which],w,h,1)); CU(cudaStreamSynchronize(stream)); }
void* rt_alloc(size_t n){ void*d; CU(cudaMalloc(&d,n)); CU(cudaMemset(d,0,n)); return d; }
void rt_free(void*p){ CU(cudaFree(p)); }
void rt_zero(void*p,size_t n){ CU(cudaMemset(p,0,n)); }
void rt_put(void*d,const void*s,size_t n){ CU(cudaMemcpy(d,s,n,cudaMemcpyHostToDevice)); }
void rt_get(void*h,const void*d,size_t n){ CU(cudaMemcpy(h,d,n,cudaMemcpyDeviceToHost)); }
unsigned long long rt_tex3(const float*data,int w,int h,int d,int ch){ cudaChannelFormatDesc f=ch==4?cudaCreateChannelDesc<float4>():cudaCreateChannelDesc<float>(); cudaArray_t a; cudaExtent e=make_cudaExtent(w,h,d); CU(cudaMalloc3DArray(&a,&f,e)); cudaMemcpy3DParms c={}; c.srcPtr=make_cudaPitchedPtr((void*)data,w*4ull*ch,w,h); c.dstArray=a; c.extent=e; c.kind=cudaMemcpyHostToDevice; CU(cudaMemcpy3D(&c)); cudaResourceDesc rd={}; rd.resType=cudaResourceTypeArray; rd.res.array.array=a; cudaTextureDesc td={}; td.addressMode[0]=td.addressMode[1]=td.addressMode[2]=cudaAddressModeWrap; td.filterMode=cudaFilterModeLinear; td.readMode=cudaReadModeElementType; td.normalizedCoords=1; cudaTextureObject_t t; CU(cudaCreateTextureObject(&t,&rd,&td,0)); return t; }
}
