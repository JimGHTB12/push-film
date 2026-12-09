import ctypes as C, numpy as np, os, subprocess
ROOT='/content/megascale-world'
class F3(C.Structure): _fields_=[('x',C.c_float),('y',C.c_float),('z',C.c_float)]
class BoxO(C.Structure): _fields_=[('c',F3),('p0',C.c_float),('ax',F3),('hx',C.c_float),('ay',F3),('hy',C.c_float),('az',F3),('hz',C.c_float)]
class Puff(C.Structure): _fields_=[('c',F3),('R',C.c_float),('H',C.c_float),('dens',C.c_float),('age',C.c_float),('seed',C.c_float),('tint',F3),('ring',C.c_float)]
f=C.c_float; i=C.c_int; p=C.c_void_p; d=C.c_double; u64=C.c_ulonglong
class Params(C.Structure): _fields_=[('accum',p),('albedo',p),('normal',p),('aux',p),('env',p),('envw',i),('envh',i),('width',i),('height',i),('spp',i),('sample0',i),('frame',i),('maxd',i),('top',u64),
 ('cx',F3),('fovx',f),('cy',F3),('fovy',f),('cz',F3),('focus',f),('lens',f),('S',f),('time',f),('exposure',f),('camx',d),('camy',d),('camz',d),('sun',F3),('sunE',f),('sunAng',f),('night',f),('fogS',f),('fogH',f),('fogC',F3),('shadePlane',f),
 ('planetR',f),('amb',f),('clampv',f),('cloud',f),('seaY',f),('kappa',f),('lns',f),('logh0',f),('discs',p),('ndiscs',i),('nbox',i),('lamps',p),('cells',p),('nrho',i),('naz',i),('rho0',f),('drho',f),('nlamps',i),('mode',i),('dom',p),('box',BoxO*6),('puff',Puff*16),('npuff',i),('dbg',i),('bloomflare',f),('wallT',f),('noise3',u64),('cloud3',u64),('ux',f*32),('mp',F3),('mx',F3),('my',F3),('mz',F3)]
L=C.CDLL(ROOT+'/librt.so')
L.rt_params.restype=C.POINTER(Params); L.rt_alloc.restype=p; L.rt_alloc.argtypes=[C.c_size_t]; L.rt_bytes.restype=C.c_size_t
L.rt_mesh.argtypes=[p,i,p,i,p,p,i,i,f,f]; L.rt_geo_set.argtypes=[i,i,i,f,f]; L.rt_group.argtypes=[p,i]; L.rt_top.argtypes=[p,i]; L.rt_put.argtypes=[p,p,C.c_size_t]; L.rt_get.argtypes=[p,p,C.c_size_t]; L.rt_zero.argtypes=[p,C.c_size_t]; L.rt_free.argtypes=[p]; L.rt_tex3.argtypes=[p,i,i,i,i]; L.rt_tex3.restype=u64; L.rt_pipeline.argtypes=[C.c_char_p]
INST=np.dtype([('xf','f4',(3,4)),('kind','i4'),('id','i4'),('uid','u4'),('mask','u4')])
LAMP=np.dtype([('p','f4',3),('r','f4'),('e','f4',3),('flick','f4')])
DISC=np.dtype([('p','f4',3),('r','f4'),('n','f4',3),('one','f4'),('e','f4',3),('pad','f4')])
DOMP=np.dtype([('lit','f4'),('h','f4'),('style','i4'),('top','i4'),('bot','i4'),('age','f4'),('seed','f4'),('wet','f4')])
P=None
def init():
    global P
    L.rt_init(); assert L.rt_params_size()==C.sizeof(Params),(L.rt_params_size(),C.sizeof(Params)); P=L.rt_params().contents; L.rt_pipeline((ROOT+'/dev.optixir').encode())
def oct(n):
    n=np.asarray(n,np.float32); a=np.abs(n).sum(1,keepdims=True)+1e-20; n=n/a; x,y,z=n.T; s=lambda v:np.where(v>=0,1.,-1.)
    ox=np.where(z<0,(1-np.abs(y))*s(x),x); oy=np.where(z<0,(1-np.abs(x))*s(y),y); q=lambda v:np.clip((v*.5+.5)*65535+.5,0,65535).astype(np.uint32); return q(ox)|(q(oy)<<16)
def rgba(rgb,a=1.):  # linear rgb -> gamma2 packed
    rgb=np.sqrt(np.clip(rgb,0,1)); a=np.broadcast_to(np.asarray(a,np.float32),rgb.shape[:-1]); q=lambda v:(np.clip(v,0,1)*255+.5).astype(np.uint32); return q(rgb[...,0])|(q(rgb[...,1])<<8)|(q(rgb[...,2])<<16)|(q(a)<<24)
def ptr(a): return None if a is None else a.ctypes.data
NT=[0]; TRI={}
def mesh(v,ix,n=None,col=None,mat=0,flags=0,scale=1.,p0=1.):
    v=np.ascontiguousarray(v,np.float32); ix=np.ascontiguousarray(ix,np.uint32); n=None if n is None else np.ascontiguousarray(oct(n)); col=None if col is None else np.ascontiguousarray(col,np.uint32)
    g=L.rt_mesh(ptr(v),len(v),ptr(ix),len(ix),ptr(n),ptr(col),mat,flags,scale,p0); TRI[(0,g)]=len(ix); NT[0]+=len(ix); return g
def insts(n): a=np.zeros(n,INST); a['mask']=255; return a
def group(a):
    a=np.ascontiguousarray(a); g=L.rt_group(a.ctypes.data,len(a)); TRI[(1,g)]=sum(int(c)*TRI[(int(k),int(t))] for (k,t),c in zip(*np.unique(np.stack([a['kind'],a['id']],1),axis=0,return_counts=True))); return g
def top(a): a=np.ascontiguousarray(a); L.rt_top(a.ctypes.data,len(a))
def v3(s,a): s.x,s.y,s.z=float(a[0]),float(a[1]),float(a[2])
class Film:
    def __init__(s,w,h):
        s.w,s.h=w,h; n=w*h*16; s.buf=[L.rt_alloc(n) for _ in range(4)]; P.accum,P.albedo,P.normal,P.aux=s.buf; P.width,P.height=w,h; P.envw,P.envh=512,256; s.env=L.rt_alloc(512*256*16); P.env=s.env; s.n=n; s.discs=L.rt_alloc(4096*DISC.itemsize); P.discs=s.discs; s.dom=L.rt_alloc(256*DOMP.itemsize); P.dom=s.dom
    def clear(s):
        for b in s.buf: L.rt_zero(b,s.n)
    def get(s,k):
        a=np.empty((s.h,s.w,4),np.float32); L.rt_get(a.ctypes.data,s.buf[k],s.n); return a
def put(dst,a): a=np.ascontiguousarray(a); L.rt_put(dst,a.ctypes.data,a.nbytes)
