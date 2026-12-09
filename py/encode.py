# grade + grain + encode from the stored HDR frames. usage: encode.py out.mp4 [first last step]
import sys,os,subprocess,numpy as np,time, cam,clock,post,math
from concurrent.futures import ThreadPoolExecutor
O='/content/megascale-world/frames/'; out=sys.argv[1]; a,b,st=[int(x) for x in sys.argv[2:5]] if len(sys.argv)>4 else (0,clock.NF,1); W,H=1920,1080; snd='/content/megascale-world/out/sound.wav'
SA,SR_=.012,400.
def sunvis(c,hdr):
    p=post.sunpos(c,W,H,cam.SUN)
    if p is None: return None
    x,y=p; fx=math.tan(math.radians(c['fov']/2)); r=max(2,int(SA/fx*W*.5*.9)); x0,x1,y0,y1=int(x)-r,int(x)+r+1,int(y)-r,int(y)+r+1
    if x1<0 or y1<0 or x0>=W or y0>=H: return None
    q=hdr[max(y0,0):max(y1,0),max(x0,0):max(x1,0),0]; return (x,y,float(np.minimum(q,SR_).sum()/(SR_*3.1416*r*r))) if q.size else None
def lift(t): return float(np.exp(np.interp(t,[0,5.48,10.13,11.83],[np.log(1.30),np.log(1.48),np.log(1.48),0.])))   # open up for the push, close down as the first dominoes light
D=cam.T_DIVE; H_=cam.T_HOME
def look(t):
    'what the colourist does, on the scene clock: how far the shadows are opened, how gold the sun is, and the exposure trim'
    i=lambda a,b:float(np.interp(t,a,b)); ks=i([0,9.5,12,55,64,67,80,88,D,D+3,H_,H_+6,H_+9],[.0,.0,.85,.9,.9,.35,.4,.0,.0,.35,.5,.45,.10])
    e=i([10,13,24,30,36,47,52,64,67,D+1,D+3.5,H_-1,H_+3,H_+7],[1.,1.12,1.18,1.16,1.06,1.08,1.18,1.18,1.04,1.,1.30,1.28,1.14,1.04])
    return dict(lift=ks,gold=i([99.0,99.8,D+1.,D+2.6,H_+8,H_+10],[0,1,1,0,0,.20]),burst=i([99.05,99.22,99.6,100.9],[0,1,.45,0]),sat=i([14,26,34,50,60,64,76,80,99,99.6,D+4,H_,H_+4,H_+7,H_+10],[1.,1.08,1.22,1.18,1.04,1.06,1.06,1.,1.,1.12,1.18,1.14,1.12,1.14,1.24]),con=i([10,14,28,34,48,56,64,67,74,79,99.,99.8,D+2,H_,H_+3,H_+7,H_+10],[1.,1.06,1.08,1.20,1.18,1.08,1.06,1.24,1.24,1.,1.,1.16,1.26,1.16,1.12,1.10,1.14]),warm=i([99.,99.6,D+3,H_,H_+3,H_+6.5,H_+9.5],[0,.5,.8,.45,.15,.25,.95])),e
def grade(f,hdr=None):
    hdr=np.load(O+'%05d.npy'%f).astype(np.float32) if hdr is None else hdr; t=clock.scene((f+.5)/clock.FPS); c=cam.at(t); k,e=look(t); im=post.finish(hdr,c['exp']*lift(t)*e,t,cam.day(t),sunvis(c,hdr),f,**k); x=f/clock.FPS; k=np.clip((clock.LEN-.12-x)/.8,0,1); return im if k>=1 else (im*(k*k*(3-2*k))+.5).astype(np.uint8)
if __name__=='__main__':
    full=(a,b,st)==(0,clock.NF,1); cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(clock.FPS),'-i','-']+(['-i',snd] if full else [])+['-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','slow','-crf','18','-maxrate','45M','-bufsize','60M','-profile:v','high','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv']+(['-af','volume=-0.4dB','-c:a','aac','-b:a','320k'] if full else [])+['-movflags','+faststart',out]; p=subprocess.Popen(cmd,stdin=subprocess.PIPE); t0=time.time(); ex=ThreadPoolExecutor(8); fs=list(range(a,b,st)); q=[]; i=0
    for k,f in enumerate(fs):
        while i<len(fs) and len(q)<16: q.append(ex.submit(lambda g:np.load(O+'%05d.npy'%g).astype(np.float32),fs[i])); i+=1
        p.stdin.write(grade(f,q.pop(0).result()).tobytes())
        if k%300==0: print(k,round(time.time()-t0),flush=True)
    p.stdin.close(); p.wait(); print('ENCODED',p.returncode)
