# picture/sound sync measured only from the delivered film.mp4
import subprocess,numpy as np,clock,chain as ch
from scipy.io import wavfile
w,h=160,90; p=subprocess.run(['ffmpeg','-v','error','-i','/content/megascale-world/film.mp4','-vf',f'scale={w}:{h}:flags=area,format=gray','-f','rawvideo','-'],capture_output=True).stdout; V=np.frombuffer(p,np.uint8).reshape(-1,h,w).astype(float)
sr,a=wavfile.read('/content/megascale-world/out/film_audio.wav'); a=a.astype(float).mean(1); a/=abs(a).max(); hp=np.diff(a); e=np.sqrt(np.convolve(hp**2,np.ones(96)/96,'same'))
d=np.sort((V[1:]-V[:-1]).reshape(len(V)-1,-1),1)[:,-300:].mean(1)   # brightest rise in any 2% of the picture between frames
r=[]
for i in range(1,ch.N+1):
    T=clock.film(ch.TI[i]); k=int(T*30); s=slice(max(k-3,0),k+6); kv=s.start+int(d[s].argmax()); vt=(kv+1)/30.
    x0=int((T-.08)*sr); q=e[x0:x0+int(.2*sr)]; g=np.convolve(q,np.r_[np.ones(240),-np.ones(240)]/240,'same'); at=T-.08+g.argmax()/sr; r.append((vt-at)*1000)
r=np.array(r); print('picture minus sound ms',r.round().astype(int).tolist()); print('median %.0f, within 40 ms: %d of %d'%(np.median(r),(abs(r)<=40).sum(),len(r)))
