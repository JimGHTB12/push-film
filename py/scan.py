# glitch scan: every stored frame against the mean of its neighbours. usage: scan.py step
import sys; st=int(sys.argv[1]); sys.argv=['x','x']
import encode,numpy as np,os,torch,torch.nn.functional as F,clock,chain as ch
T=[];fs=[]
for f in range(0,clock.NF,st):
    if not os.path.exists(encode.O+'%05d.npy'%f): continue
    g=torch.from_numpy(encode.grade(f)).cuda().float().permute(2,0,1)[None]; T.append(F.avg_pool2d(g,24).mean(1)[0].cpu().numpy()); fs.append(f)
T=np.stack(T); fs=np.array(fs); np.savez('/content/megascale-world/srv/scan%d.npz'%st,T=T,fs=fs)
m=T.mean((1,2)); d=np.abs(T[1:-1]-(T[:-2]+T[2:])/2); s=d.max((1,2)); a=d.mean((1,2)); loc=np.array([np.median(a[max(0,i-8):i+9]) for i in range(len(a))]); r=a/(loc+.15)
hits=[clock.film(x) for x in ch.TI[:ch.N+1]]
print('frames',len(fs),'mean level min/max',m.min(),m.max())
for i in np.argsort(-r)[:22]: f=fs[i+1]; n=min(hits,key=lambda x:abs(x-f/30)); print(f,'%.2fs'%(f/30),'ratio %.1f mean %.2f block %.0f'%(r[i],a[i],s[i]),'nearest strike %.2fs away'%(f/30-n))
