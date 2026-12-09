#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <cstdio>
int main(){ cudaFree(0); int n=0; cudaGetDeviceCount(&n); printf("devs %d\n",n);
 OptixResult r=optixInit(); printf("optixInit %d %s\n",(int)r,optixGetErrorName(r)); 
 OptixDeviceContext c; OptixDeviceContextOptions o={}; r=optixDeviceContextCreate(0,&o,&c); printf("ctx %d %s\n",(int)r,optixGetErrorName(r));
 unsigned v=0; optixDeviceContextGetProperty(c,OPTIX_DEVICE_PROPERTY_RTCORE_VERSION,&v,sizeof v); printf("rtcore %u\n",v);
 optixDeviceContextGetProperty(c,OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS,&v,sizeof v); printf("max inst %u\n",v);
 optixDeviceContextGetProperty(c,OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH,&v,sizeof v); printf("max depth %u\n",v);
 OptixDenoiserOptions d={}; d.guideAlbedo=1; d.guideNormal=1; OptixDenoiser dn; r=optixDenoiserCreate(c,OPTIX_DENOISER_MODEL_KIND_AOV,&d,&dn); printf("denoiser %d %s\n",(int)r,optixGetErrorName(r)); }
