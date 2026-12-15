"""Reload prepared files and check data contracts; not a notebook execution test."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,platform,time
import numpy as np,pandas as pd,scipy
root=Path(__file__).resolve().parents[1];prepared=root/'prepared';results=[]
t0=time.perf_counter()
for p in sorted(prepared.glob('*.npz')):
 metadata=json.loads(p.with_suffix('.json').read_text());digest=hashlib.sha256(p.read_bytes()).hexdigest()
 assert metadata['prepared_sha256']==digest,p
 with np.load(p,allow_pickle=False) as a:
  x=a['x'];t=a['t'];fs=float(a['fs']);assert x.ndim==1 and x.shape==t.shape and len(x)>0
  assert np.isfinite(x).all() and np.isfinite(t).all() and np.all(np.diff(t)>0)
  assert fs>0 and len(x)==metadata['sample_count']
  if p.name.startswith('mimii'):assert fs==16000 and a['channels_int16'].shape==(len(x),8)
  else:assert fs==64000 and abs((len(x)-1)/(t[-1]-t[0])/fs-1)<0.001
  results.append(dict(file=p.name,bytes=p.stat().st_size,sha256=digest,shape=list(x.shape),nominal_fs_hz=fs,time_span_rate_hz=float((len(x)-1)/(t[-1]-t[0])),unit=str(a['unit']),status='PASS',arrays=list(a.files)))
p=prepared/'household_week.csv';m=json.loads(p.with_suffix('.json').read_text());f=pd.read_csv(p,parse_dates=['timestamp']);digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==m['prepared_sha256'];assert len(f)==10080 and (f.timestamp.diff().dropna()==pd.Timedelta(seconds=60)).all();assert f.value.equals(f.power_kw)
results.append(dict(file=p.name,bytes=p.stat().st_size,sha256=digest,rows=len(f),missing_per_column=f.isna().sum().to_dict(),status='PASS'))
report=dict(executed_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,runtime_s=time.perf_counter()-t0,results=results,scope='Prepared dataset retrieval/parsing/reload evidence only; not notebook execution or physical calibration approval.')
(root/'Data_Validation/validation_manifest.json').write_text(json.dumps(report,indent=2)+'\n');print('PASS',len(results),'prepared files;',round(report['runtime_s'],3),'s')
