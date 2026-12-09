import numpy as np, subprocess, scene, shot, cam, rt, chain as ch, time, soundfile as sf
W=scene.World(.5); W.finish(); shot.defaults(W.P); w,h,fps=640,360,20; F=rt.Film(w,h); out='/content/megascale-world/out/'
sr=48000; n=int(cam.T_END*sr); a=np.zeros(n+sr*8)
for i in range(ch.N+1):
    t0=ch.TI[min(i+0,ch.N)]; f=1600*ch.RS**(-i*.42); d=.15+i*.12; t=np.arange(int(d*5*sr))/sr; s=sum(np.sin(2*np.pi*f*k*t)*np.exp(-t/(d/k))/k for k in (1,2.76,5.4)); k=int(t0*sr); e=min(len(a),k+len(s)); a[k:e]+=s[:e-k]*.3
sf.write(out+'wp.wav',a[:n]/abs(a).max()*.6,sr)
p=subprocess.Popen(f'ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r {fps} -i - -i {out}wp.wav -c:v libx264 -crf 20 -pix_fmt yuv420p -c:a aac -shortest {out}workprint1.mp4'.split(),stdin=subprocess.PIPE)
t0=time.time()
for k in range(int(cam.T_END*fps)):
    t=k/fps; c=cam.at(t); im=shot.render(W,F,t,c,16); p.stdin.write((shot.tonemap(np.maximum(im*c['exp'],0))**(1/2.2)*255).astype(np.uint8).tobytes())
p.stdin.close(); p.wait(); print('wp',time.time()-t0)
