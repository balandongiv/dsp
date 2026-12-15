# Data preparation and classroom loading — v0.2

Students use prepared local files. Large archive downloads and archive extraction are instructor preparation, outside teaching time; this is administrative preparation, not extra conceptual lab work.

## Load locally

```python
from pathlib import Path
import numpy as np
import pandas as pd
p = Path('01_Datasets/prepared')  # run from package root
with np.load(p/'paderborn_healthy.npz', allow_pickle=False) as d:
    x, fs, source_t = d['x'], float(d['fs']), d['t']
    unit = str(d['unit'])
energy = pd.read_csv(p/'household_week.csv', parse_dates=['timestamp'])
```

Read corresponding JSON before interpreting units. x uses native uncalibrated Paderborn amplitudes; MIMII x uses normalised digital full scale. No physical acceleration or sound-pressure conversion is authorised. The explicit n/fs grid may be used for nominal-grid DSP; original Paderborn t is preserved and must not be silently relabelled as perfectly uniform.

## Reproduce acquisition

The convenience wrapper `python 01_Datasets/Data_Validation/run_preparation.py` resolves paths relative to the delivered package and sequences the steps below. It checks full downloaded archive hashes before preparation. Component retrieval/preparation scripts were executed; this final convenience wrapper has not itself been executed as a complete clean rebuild. Instructors should perform that check before relying on a new download.

From a writable copy of the course root (parent of DSP_Industrial_Physics), create data_cache. Retrieve without credentials:

- https://groups.uni-paderborn.de/kat/BearingDataCenter/K001.rar
- https://groups.uni-paderborn.de/kat/BearingDataCenter/KA01.rar
- https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip (save as household.zip).

Use urllib.request.urlretrieve or curl -L --fail. Full Paderborn archives are approximately166MB and159MB; UCI approximately20MB compressed. Verify archive SHA256 against prepared JSON, then use Data_Validation/prepare_paderborn_more.py and prepare_fast_slow.py. These preparation scripts use libarchive-c (system libarchive required), SciPy, NumPy and pandas. The preliminary prepare_fast_slow script expects data_cache/paderborn_sample.mat extracted from K001/N15_M07_F10_K001_1.mat. The separate extraction script processes full archives directly; run it to obtain the same NPZ files and preserve exact provenance in JSON. Re-run validation after preparation.

For acoustic members run Data_Validation/retrieve_mimii_members.py from the same working location. It uses only Python standard-library HTTP range access plus zipfile, retrieving three normal and three abnormal valve/model00 clips from the official6dB archive. It checks member decompression CRC, not the full multi-GB archive hash. Server support for Range206 is required; failure should be reported, never replaced with an unlabelled simulated signal. Prepared files allow offline teaching if a future server is unavailable.

The retrieval scripts were executed in this session; archive-loading preparation succeeded. A separate final validation report records prepared-file reload checks. Source binaries are not bundled, but original WAV integer arrays are retained in acoustic NPZ. Do not treat successful dataset parsing as successful execution of every teaching notebook.

## Exact preparation path contract and instructor dependencies
Keep the top-level directory named `DSP_Industrial_Physics` when running the acquisition wrapper: child preparation scripts currently use that exact relative name. The wrapper changes to its parent and requires the existing attribution metadata files retained in this delivered package to validate original source hashes. Student notebooks themselves locate their root dynamically and do not need this acquisition step. Install `Code_Validation/requirements.txt` plus `01_Datasets/requirements_preparation.txt`; a system libarchive library is also required. A full clean acquisition-wrapper rebuild remains NOT EXECUTED. All component acquisitions were executed; the corrected six-record Paderborn metadata-generation regression was separately rebuilt in a temporary directory and arrays matched the delivered files. SeeData_Validation/metadata_regression_rebuild.json.
