from pathlib import Path
import libarchive,numpy as np,json,hashlib
from scipy.io import loadmat
from io import BytesIO
root=Path('DSP_Industrial_Physics/01_Datasets/prepared');base=json.loads((root/'paderborn_healthy.json').read_text())
for state,code in [('healthy','K001'),('damaged','KA01')]:
 archive=Path('data_cache')/(code+'.rar')
 targets={f'{code}/N15_M07_F10_{code}_{n}.mat':n for n in range(1,4)}
 with libarchive.file_reader(str(archive)) as a:
  for e in a:
   if e.pathname not in targets:continue
   n=targets.pop(e.pathname);raw=b''.join(e.get_blocks());d=loadmat(BytesIO(raw),simplify_cells=True)[f'N15_M07_F10_{code}_{n}'];ys={v['Name']:v['Data'] for v in d['Y']};t=d['X'][1]['Data']
   stem=f'paderborn_{state}'+('' if n==1 else f'_{n}');p=root/(stem+'.npz')
   np.savez_compressed(p,x=ys['vibration_1'],current_1=ys['phase_current_1'],current_2=ys['phase_current_2'],t=t,fs=64000.,unit='native amplitude (calibration unverified)')
   m=base.copy();m["authenticity"]="Experimental instrumented test rig; "+("healthy bearing state" if state=="healthy" else "KA01 artificially damaged bearing state")+"; not an in-service factory diagnosis.";m.update(sample_count=len(t),nominal_duration_s=len(t)/64000.,elapsed_original_s=float(t[-1]-t[0]),duration_convention="nominal_duration_s is N/fs; elapsed_original_s is last minus first exported timestamp.",transformation='Copied full recording: vibration_1, phase_current_1, phase_current_2 and original HostService time. No filtering, resampling or amplitude scaling.',original_member=e.pathname,original_member_sha256=hashlib.sha256(raw).hexdigest(),original_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),download_url=f'https://groups.uni-paderborn.de/kat/BearingDataCenter/{code}.rar',prepared_file=p.name,prepared_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),condition=f'{code} '+('healthy' if state=='healthy' else 'artificially damaged outer ring bearing')+', N15_M07_F10 operating condition',original_time_start=float(t[0]),original_time_end=float(t[-1]),dt_mean_s=float(np.diff(t).mean()),dt_min_s=float(np.diff(t).min()),dt_max_s=float(np.diff(t).max()),limitations=['Physical amplitude units/calibration not verified; no absolute acceleration or current diagnosis.','Matched test-rig recording, not a field fault diagnostic validation.','Never split overlapping windows from the same recording across reference/test without acknowledging dependence.'])
   (root/(stem+'.json')).write_text(json.dumps(m,indent=2)+'\n');print(stem,len(t))
   if not targets:break
