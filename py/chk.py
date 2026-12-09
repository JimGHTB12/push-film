import numpy as np, scipy.io.wavfile as wf, scipy.signal as s, clock, chain as ch, sys
sr,x=wf.read(sys.argv[1] if len(sys.argv)>1 else '/content/megascale-world/out/sound.wav'); x=x.astype(float)/(2**31 if x.dtype==np.int32 else 32768); m=x.mean(1); e=np.abs(s.sosfilt(s.butter(2,[900,9000],'band',fs=sr,output='sos'),m)); e=s.sosfiltfilt(s.butter(2,120,'low',fs=sr,output='sos'),e); d=np.maximum(np.diff(np.log(e+1e-4)),0); o=[]
for i in range(1,39): t=float(clock.film(ch.TI[i])); a=int((t-.08)*sr); w=d[a:a+int(.16*sr)]; o.append((np.argmax(w)/sr-.08)*1000)
print('onset error ms:',np.round(o).astype(int).tolist())
f,P=s.welch(m,sr,nperseg=16384); 
for a,b in ((0,124),(8,20),(30,60),(62,80),(94,105),(110,123)):
    f,P=s.welch(m[a*sr:b*sr],sr,nperseg=16384); L=[]
    for c in (31,63,125,250,500,1000,2000,4000,8000,16000): q=(f>c/2**.5)&(f<c*2**.5); L.append(round(10*np.log10(P[q].sum()*(f[1]-f[0])+1e-14)))
    print((a,b),'octaves 31..16k dB',L)
print('stereo corr',round(float(np.corrcoef(x[:,0],x[:,1])[0,1]),2),'dc',x.mean(0),'peak',np.abs(x).max())
