import numpy as np, scipy.io.wavfile as wf, scipy.signal as s, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, clock, chain as ch, sys
sr,x=wf.read('/content/megascale-world/out/sound.wav'); x=x/2**31; b=np.load('/content/megascale-world/out/sound_bus.npy'); t=np.arange(b.shape[1])*.1
f,ax=plt.subplots(3,1,figsize=(19,13)); 
for q,n,c in zip(b,('fx','music','ambience','master'),('#d55','#59c','#5a5','k')): ax[0].plot(t,20*np.log10(q+1e-6),color=c,label=n,lw=1 if n!='master' else 1.6)
ax[0].set_ylim(-65,0); ax[0].legend(); ax[0].grid(); ax[0].set_xlim(0,t[-1]); ax[0].set_xticks(range(0,124,5))
F,T,S=s.spectrogram(x.mean(1),sr,nperseg=4096,noverlap=2048); ax[1].pcolormesh(T,F[1:],10*np.log10(S[1:]+1e-12),vmin=-110,vmax=-30,shading='auto',cmap='magma'); ax[1].set_yscale('log'); ax[1].set_ylim(25,18000); ax[1].set_xlim(0,t[-1]); ax[1].set_xticks(range(0,124,5))
ax[2].plot(np.arange(0,len(x),24)/sr,x[::24,0],lw=.3,color='k'); ax[2].set_xlim(0,t[-1]); ax[2].set_xticks(range(0,124,5))
for i in range(1,39): ax[2].axvline(clock.film(ch.TI[i]),color='r',lw=.4)
plt.tight_layout(); plt.savefig('/content/megascale-world/out/sound.png',dpi=75)
