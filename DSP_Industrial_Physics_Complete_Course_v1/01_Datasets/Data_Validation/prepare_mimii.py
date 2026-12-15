"""Prepare already retrieved original MIMII WAV members; no calibration claim."""
from pathlib import Path
from scipy.io import wavfile
import numpy as np,json,hashlib
from datetime import datetime,timezone
outdir=Path('DSP_Industrial_Physics/01_Datasets/prepared')
for state in ['normal','abnormal']:
 for i in range(3):
  p=Path('data_cache')/f'mimii_{state}_{i:08d}.wav'
  if not p.exists():continue
  fs,y=wavfile.read(p)
  assert fs==16000 and y.shape==(160000,8) and y.dtype==np.int16
  stem='mimii_valve_'+state+('' if i==0 else f'_{i+1}')
  out=outdir/(stem+'.npz')
  np.savez_compressed(out,x=y[:,0].astype(float)/32768,channels_int16=y,t=np.arange(len(y))/fs,fs=float(fs),unit='normalised digital full scale')
  m={'dataset':'MIMII public1.0 teaching subset','producer':'Hitachi, Ltd.','attribution':'Purohit et al. (2019), MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection. https://doi.org/10.5281/zenodo.3384388','source_url':'https://zenodo.org/records/3384388','download_url':'https://zenodo.org/records/3384388/files/6_dB_valve.zip','original_member':f'valve/id_00/{state}/{i:08d}.wav','original_member_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'prepared_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'license':'CC BY-SA 4.0','license_url':'https://creativecommons.org/licenses/by-sa/4.0/','prepared_utc':datetime.now(timezone.utc).isoformat(),'sample_rate_hz':int(fs),'sample_count':len(y),'original_shape':list(y.shape),'original_dtype':str(y.dtype),'unit':'normalised digital full scale; not calibrated sound pressure','sensor':'eight-channel microphone array; channel0 selected for x','condition':f'valve, model id00, {state} labelled recording, factory-background mixture at archive SNR condition6dB','transformation':'Original8-channel int16 array retained as channels_int16; x selects channel0 and divides by32768; t is sample-relative n/fs, not clock timestamp; no denoising or resampling.','authenticity':'Measured machine sound and measured factory-background sound mixed to construct noise condition; not untouched field monitoring.','validation':'Partial HTTP206 archive reads, Python zipfile member decompression with CRC check, scipy wavfile read;16000Hz,int16,160000x8 verified.','limitations':['No pressure calibration: no Pa,dB SPL or acoustic power claims.','No clean machine reference: unchanged-file SNR improvement cannot be measured.','No time-delay geometry or propagation claim.','Do not infer a particular machine fault solely from a label or feature threshold.']}
  out.with_suffix('.json').write_text(json.dumps(m,indent=2)+'\n');print(out.name)
