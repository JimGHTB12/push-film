import sys,time,subprocess,numpy as np, world,shot,cam,rt,clock
w,h=960,540; a,b=0,clock.NF; st=1; out='/content/megascale-world/out/work2v.mp4'
W=world.build(.6); shot.defaults(W.P); F=rt.Film(w,h); p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p',out],stdin=subprocess.PIPE); t0=time.time()
for f in range(a,b,st):
    ft=(f+.5)/clock.FPS; t=clock.scene(ft); sh=clock.rate(ft)/60.; shot.grade(W.P,t); n=max(2,shot.subs(t,sh)//3); im=shot.render(W,F,t,cam.at,24//n*n,n,sh); p.stdin.write(shot.final(W,F,t,im,f).tobytes())
    if f%100==0: print(f,round(time.time()-t0),flush=True)
p.stdin.close(); p.wait()
