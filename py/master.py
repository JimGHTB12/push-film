# resumable master: renders every frame of the film to disk as denoised scene-linear HDR (half float), so the grade can be redone without re-rendering
import sys,os,time,numpy as np, torch, world,shot,cam,rt,clock,dn
O='/content/megascale-world/frames/'; os.makedirs(O,exist_ok=True); a=int(sys.argv[1]) if len(sys.argv)>1 else 0; b=int(sys.argv[2]) if len(sys.argv)>2 else clock.NF; st=int(sys.argv[3]) if len(sys.argv)>3 else 1
def spp(t): return 192 if (t<15 or t>cam.T_HOME-2.5) else 128
def frame(W,F,f):
    ft=(f+.5)/clock.FPS; t=clock.scene(ft); sh=clock.rate(ft)/60.; shot.grade(W.P,t); n=shot.subs(t,sh); s=max(1,round(spp(t)/n)); shot.render(W,F,t,cam.at,s*n,n,sh,seed=f*7+3); return t,dn.apply(F,cam.at(t)['exp'])
if __name__=='__main__':
    todo=[f for f in range(a,b,st) if not os.path.exists(O+'%05d.npy'%f)]; todo.sort(key=lambda f:(0 if f%32==0 else 1 if f%8==0 else 2 if f%2==0 else 3,f)); sh_=int(os.environ.get('SHARD','0')); ns=int(os.environ.get('NSH','1')); todo=[f for i,f in enumerate(todo) if i%ns==sh_]; print('to do',len(todo),flush=True); W=world.build(1.); shot.defaults(W.P); F=rt.Film(1920,1080); t0=time.time()
    for k,f in enumerate(todo):
        t,h=frame(W,F,f); np.save(O+'%05d.tmp.npy'%f,h.half().cpu().numpy()); os.rename(O+'%05d.tmp.npy'%f,O+'%05d.npy'%f)
        if k%20==0: e=time.time()-t0; print(time.strftime('%H:%M'),f,'t%.2f'%t,'%.2f s/frame'%(e/(k+1)),'left %.0f min'%(e/(k+1)*(len(todo)-k-1)/60),flush=True)
    print('MASTER DONE',flush=True)
