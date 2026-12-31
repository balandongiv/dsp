"""Check values for the Part 5 storyboard. Run: python shared_values.py"""
import numpy as np, itertools, collections, sys
sys.stdout.reconfigure(encoding="utf-8")
def feats(x):
    x=np.asarray(x,float); c=x-x.mean(); s=x.std(); rms=np.sqrt((x**2).mean()); pk=abs(x).max(); mav=abs(x).mean()
    d=np.diff(x); q1,q3=np.percentile(x,[25,75])
    r=dict(mean=x.mean(),median=np.median(x),var=s**2,sd=s,pk=pk,p2p=np.ptp(x),rms=rms,mav=mav,CF=pk/rms,shape=rms/mav,impulse=pk/mav,
      clearance=pk/np.mean(np.sqrt(abs(x)))**2,skew=(c**3).mean()/s**3,kurt=(c**4).mean()/s**4,
      MAD=np.median(abs(x-np.median(x))),IQR=q3-q1,WL=abs(d).sum(),SSC=int(sum(d[i]*d[i+1]<0 for i in range(len(d)-1))),
      ZC=int(sum(x[i]*x[i+1]<0 for i in range(len(x)-1))),WAMP3=int((abs(d)>=3).sum()))
    return {k:round(float(v),3) for k,v in r.items()}
def perm(x,m=3):
    c=collections.Counter(tuple(np.argsort(x[i:i+m],kind='stable')) for i in range(len(x)-m+1)); p=np.array(list(c.values()))/sum(c.values())
    return dict(c),round(float(-(p*np.log2(p)).sum()),3)
def tkeo(x): x=np.asarray(x,float); return (x[1:-1]**2-x[:-2]*x[2:]).round(2).tolist()
r2=2*np.sqrt(2)
R={"A smooth sine":[0,2,r2,2,0,-2,-r2,-2],"B two impacts":[0,0,4,0,0,0,-4,0],"C one-sided":[0,-2,4,-2,0,-2,2,0],
   "D calm":[1,-1,2,-2,1,-1,2,-2],"D+spike":[1,-1,2,-2,1,-1,20,-2],"D+offset 4":[5,3,6,2,5,3,6,2],"steps [1,3,2,5,4]":[1,3,2,5,4]}
for k,v in R.items(): print(k,np.round(v,2).tolist(),feats(v),"TKEO",tkeo(v),sep="\n  ")
print("perm zigzag",perm([1,2,3,4,5,6]),perm([4,7,9,10,6,11,3]))
def H(p): p=np.array(p,float); p=p[p>0]; return round(float(-(p*np.log2(p)).sum()),3)
print("Shannon 4 equal",H([.25]*4),"all one",H([1]),"6,1,1 of 8",H([.75,.125,.125]))
rng=np.random.default_rng(5); fs=10000; t=np.arange(fs)/fs
base=rng.normal(0,1.8,fs)
def add(b,A):
    x=b.copy()
    for k in range(50,fs,200): n=np.arange(60); e=x[k:k+60]; e+=(A*np.exp(-n/8)*np.sin(1.45*n))[:len(e)]
    return x
S=lambda x:{k:v for k,v in feats(x).items() if k in("rms","kurt","CF","skew","pk")}
print("healthy",S(base)); print("early",S(add(base,14))); g=base.copy(); g[5000]=25; print("one glitch N=10000",S(g)); print("one glitch N=1000",S(g[4500:5500]))
big=rng.normal(0,6,fs); print("late broadband",S(big))
w=add(base,40); print("strong true",S(w),"clipped at 6",S(np.clip(w,-6,6)))
sh=add(base,14); print("shuffled",S(rng.permutation(sh)))
s=np.sin(2*np.pi*50*t); 
def hj(x): d=np.diff(x); dd=np.diff(d); m=np.sqrt(d.var()/x.var()); return round(float(x.var()),3),round(float(m),4),round(float(np.sqrt(dd.var()/d.var())/m),3)
print("Hjorth 50 Hz, 100 Hz, mix (fs 10 kHz)",hj(s),hj(np.sin(2*np.pi*100*t)),hj((s+0.5*np.sin(2*np.pi*300*t))))
