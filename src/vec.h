#pragma once
#define FN static __forceinline__ __device__
FN float3 f3(float a,float b,float c){ return make_float3(a,b,c);} FN float3 f3(float a){ return make_float3(a,a,a);} FN float2 f2(float a,float b){ return make_float2(a,b);} 
FN float3 operator+(float3 a,float3 b){return f3(a.x+b.x,a.y+b.y,a.z+b.z);} FN float3 operator-(float3 a,float3 b){return f3(a.x-b.x,a.y-b.y,a.z-b.z);} FN float3 operator-(float3 a){return f3(-a.x,-a.y,-a.z);} 
FN float3 operator*(float3 a,float3 b){return f3(a.x*b.x,a.y*b.y,a.z*b.z);} FN float3 operator*(float3 a,float s){return f3(a.x*s,a.y*s,a.z*s);} FN float3 operator/(float3 a,float s){return a*(1.f/s);} 
FN float2 operator+(float2 a,float2 b){return f2(a.x+b.x,a.y+b.y);} FN float2 operator-(float2 a,float2 b){return f2(a.x-b.x,a.y-b.y);} FN float2 operator*(float2 a,float s){return f2(a.x*s,a.y*s);} 
FN float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;} FN float dot(float2 a,float2 b){return a.x*b.x+a.y*b.y;} FN float3 cross(float3 a,float3 b){return f3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);} 
FN float length(float3 a){return sqrtf(dot(a,a));} FN float length(float2 a){return sqrtf(dot(a,a));} FN float3 norm(float3 a){ float l=dot(a,a); return l>1e-38f?a*(1.f/sqrtf(l)):f3(0,1,0);} 
FN float clampf(float x,float a,float b){return fmaxf(a,fminf(b,x));} FN float lerp(float a,float b,float t){return a+(b-a)*t;} FN float3 lerp3(float3 a,float3 b,float t){return a+(b-a)*t;} 
FN float smooth(float a,float b,float x){ float t=clampf((x-a)/(b-a),0,1); return t*t*(3-2*t);} FN float3 floor3(float3 a){return f3(floorf(a.x),floorf(a.y),floorf(a.z));} FN float3 exp3(float3 a){return f3(expf(a.x),expf(a.y),expf(a.z));} 
FN float lum(float3 c){return .2126f*c.x+.7152f*c.y+.0722f*c.z;} FN float fractf(float x){return x-floorf(x);} FN float3 abs3(float3 a){return f3(fabsf(a.x),fabsf(a.y),fabsf(a.z));}
