"""Administrative precompute: same measured excerpt as notebook; no extra classroom algorithm."""
from pathlib import Path
import sys
import numpy as np
from scipy.signal import stft
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from shared.course_data import load_signal
m=load_signal(); x=m['x']; fs=m['fs']; N=4096
anchor=int(np.argmax(np.abs(x)))
start=int(np.clip(anchor-N//2,0,len(x)-N))
z=x[start:start+N].copy(); z=z-z.mean()
f,t,S=stft(z,fs=fs,window='hann',nperseg=256,noverlap=192,boundary=None,padded=False,scaling='spectrum')
np.savez_compressed(Path(__file__).with_name('STFT_Comparison.npz'),x=z,fs=fs,start=start,f=f,t=t,magnitude=np.abs(S))
print('Prepared same-window STFT; start',start,'samples; fs',fs)
