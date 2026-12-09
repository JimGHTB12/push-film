import scipy.io.wavfile as wf, scipy.signal as s, numpy as np, clock, chain as ch, sys
sr,x=wf.read(sys.argv[1] if len(sys.argv)>1 else '../out/sound.wav'); x=x.astype(float)/(2**31 if x.dtype==np.int32 else 32768); m=x.mean(1)
lo=np.sqrt(s.sosfiltfilt(s.butter(2,25,'low',fs=sr,output='sos'),m*m).clip(1e-12)); c=[]
for i in range(1,39): t=int(float(clock.film(ch.TI[i]))*sr); c.append(20*np.log10(lo[t:t+int(.08*sr)].max()/lo[t-int(.35*sr):t-int(.15*sr)].mean()))
print('blow over the bed just before it, dB',np.round(c,1).tolist())
