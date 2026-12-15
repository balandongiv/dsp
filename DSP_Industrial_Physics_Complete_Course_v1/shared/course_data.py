"""Offline course loaders. Missing measured data is an error, never synthetic fallback."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / '01_Datasets' / 'prepared'

def load_signal(name='paderborn_healthy'):
    """Measured Paderborn healthy-bearing vibration in documented native units."""
    if not name.replace('_','').isalnum():
        raise ValueError('Use a named prepared subset, not an arbitrary path')
    path = PREPARED / (name+'.npz')
    if not path.exists():
        raise FileNotFoundError('Verified measured subset missing: '+str(path))
    with np.load(path, allow_pickle=False) as z:
        x = np.asarray(z['x'], dtype=float).reshape(-1)
        fs = float(z['fs'])
        source_unit = str(z['unit'])
        # Keep plot labels short; the unverified calibration is retained separately.
        unit = 'native amplitude' if source_unit.startswith('native amplitude') else source_unit
        t = np.asarray(z['t'], dtype=float) if 't' in z else np.arange(len(x))/fs
    meta_path = PREPARED / (name+'.json')
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    assert x.ndim == 1 and len(x)>1 and np.isfinite(x).all() and fs>0
    return dict(x=x,fs=fs,t=t,unit=unit,source_unit=source_unit,
                calibration_note='Absolute physical calibration is unverified; do not report m/s², g, A, Pa or dB SPL from these values.',measured=True,
                provenance=metadata.get('dataset','Paderborn University KAt Bearing DataCenter')+'; '+name+'; attributed teaching excerpt',
                metadata=metadata)

def load_audio(name='mimii_valve_normal'):
    """Authentic MIMII mixed-background valve audio, uncalibrated digital full scale."""
    result=load_signal(name)
    result['provenance']='MIMII public 1.0, Hitachi; measured valve audio with mixed factory background; '+name
    return result

def load_slow():
    """Measured UCI household active power, kW; gaps are retained."""
    path = PREPARED / 'household_week.csv'
    frame = pd.read_csv(path,parse_dates=['timestamp'])
    source = next((c for c in ['power_kw','Global_active_power','value'] if c in frame),None)
    if source is None:
        raise ValueError('Prepared household file has no recognised active-power column')
    out = pd.DataFrame({'timestamp':frame['timestamp'],'value':pd.to_numeric(frame[source],errors='coerce')})
    meta_path=PREPARED/'household_week.json'
    meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(unit='kW',measured=True,provenance='UCI Individual Household Electric Power Consumption; domestic energy, not PV or industrial-plant measurements',interval_seconds=60)
    return out,meta

def reference_signal(kind='transient',fs=1000,duration=2,seed=2026):
    """Controlled educational references, never measured data."""
    t=np.arange(int(round(fs*duration)))/fs
    if len(t)<2 or fs<=0: raise ValueError('Positive sampling rate and at least two samples required')
    if kind=='transient':
        x=.2*np.sin(2*np.pi*20*t)+np.exp(-((t-.45*duration)/.008)**2)
    elif kind=='tone': x=np.sin(2*np.pi*50*t)
    elif kind=='chirp':
        from scipy.signal import chirp
        x=chirp(t,f0=20,f1=min(200,.35*fs),t1=duration)
    elif kind=='noise': x=np.random.default_rng(seed).normal(0,1,len(t))
    else: raise ValueError('Unknown controlled reference: '+kind)
    return t,x
