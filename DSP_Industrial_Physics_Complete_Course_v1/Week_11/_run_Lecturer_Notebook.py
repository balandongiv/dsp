import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import sys
root = next((q for q in [Path.cwd(), *Path.cwd().parents] if (q/'COURSE_MASTER.md').exists()), None)
if root is None:
    candidate = Path.cwd()/'DSP_Industrial_Physics'
    if (candidate/'COURSE_MASTER.md').exists(): root = candidate
if root is None: raise RuntimeError('Run from package root, parent workspace, or Week_11')
sys.path.insert(0, str(root))
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate, correlation_lags
from shared.course_data import load_audio
plt.rcParams.update({'figure.figsize': (9, 3.5), 'axes.grid': True})

def bounded_similarity(x, y, bound):
    # Global centring; denominator uses exactly the same overlapping samples.
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Finite one-dimensional arrays required')
    x = x-x.mean(); y = y-y.mean()
    if np.linalg.norm(x)==0 or np.linalg.norm(y)==0: raise ValueError('No varying signal')
    if not 0 <= bound < min(len(x),len(y))//2: raise ValueError('Require substantial overlap')
    r = correlate(x,y,mode='full',method='fft')
    all_lags = correlation_lags(len(x),len(y),mode='full')
    keep = np.abs(all_lags)<=bound
    lags = all_lags[keep]; score = np.full(len(lags),np.nan)
    for j,k in enumerate(lags):
        lo=max(0,int(k)); hi=min(len(x),len(y)+int(k))
        a=x[lo:hi]; b=y[lo-int(k):hi-int(k)]
        den=np.linalg.norm(a)*np.linalg.norm(b)
        if den>0: score[j]=r[keep][j]/den
    if not np.isfinite(score).any(): raise ValueError('No valid overlap energies')
    k=int(lags[np.nanargmax(score)])
    return lags,score,k

# Explicitly synthetic, nonperiodic software reference: not an industrial measurement.
rng=np.random.default_rng(2026)
a=rng.normal(size=1000)
b=np.r_[np.zeros(17),a[:-17]]
_,_,k_ref=bounded_similarity(a,b,50)
assert k_ref == -17, (k_ref, 'Incorrect argument or lag convention')
try:
    bounded_similarity(np.ones(100),np.ones(100),10)
except ValueError:
    pass
else:
    raise AssertionError('Constant input must be rejected')
print('Known nonperiodic sign reference passed')

data=load_audio()
fs=float(data['fs']); x=np.asarray(data['x'][:int(fs)],float)
assert fs==16000 and len(x)==16000 and np.isfinite(x).all()
unit=data['unit']
print(data['provenance']); print('fs /Hz:',fs,'unit:',unit)
print('Measured source; y below is constructed, not a second sensor recording.')

delay_samples=64
# Zero-filled finite delay: no np.roll wraparound; explicit gain and offset.
y=0.8*np.r_[np.zeros(delay_samples),x[:-delay_samples]]+0.02
bound=160
lags,score,k=bounded_similarity(x,y,bound)
estimated_delay=-k/fs
assert k == -delay_samples, (k,delay_samples)
assert np.nanmax(np.abs(score))<=1+1e-10
print('Peak lag /sample:',k,'delay of y relative x /ms:',estimated_delay*1000)
print('Peak score:',float(np.nanmax(score)),'zero-lag score:',float(score[lags==0][0]))

t=np.arange(len(x))/fs
fig,ax=plt.subplots()
view=(t>=0.05)&(t<0.08)
ax.plot(t[view]*1000,x[view],label='x: measured excerpt',lw=1)
ax.plot(t[view]*1000,y[view],label='y: constructed delayed/gain/offset copy',lw=1)
ax.set(xlabel='Record-relative time /ms',ylabel=unit,title='Controlled alignment exercise; uncalibrated audio')
ax.legend(fontsize=8); fig.tight_layout(); plt.show()
fig,ax=plt.subplots()
ax.plot(lags,score,label='Globally centred overlap-energy similarity')
ax.axvline(k,color='r',ls='--',label='Selected lag')
ax.set(xlabel='Lag k /samples in correlate(x, y)',ylabel='Similarity /dimensionless',title='Negative lag means y is later, for this argument order')
ax.legend(fontsize=8); fig.tight_layout(); plt.show()

# Parameter experiment: deliberately inadequate lag search, not a valid estimate.
small_bound=32
small_lags,small_score,small_k=bounded_similarity(x,y,small_bound)
print('Restricted peak lag:',small_k,'true constructed lag is excluded')
assert -delay_samples not in small_lags
# Restore bound=160 for the primary result. Do not equate a restricted maximum with truth.
