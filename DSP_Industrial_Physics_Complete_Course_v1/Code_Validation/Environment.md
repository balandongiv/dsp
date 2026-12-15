# Executed environment

Python 3.12.14; Linux x86_64. NumPy/SciPy/pandas/Matplotlib supplied by runtime; notebook and wavelet dependencies installed for this task.

```text
numpy==2.3.5
scipy==1.17.0
pandas==2.2.3
matplotlib==3.10.8
PyWavelets==1.8.0
nbformat==5.11.1
nbclient==0.11.0
ipykernel==7.4.0
```

Notebook code is tested in separate fresh Python processes with IPython cell semantics, Agg figures, declared local working directories and no network downloads. Both TCP and IPC Jupyter kernel startup were attempted and denied by environment socket permissions before teaching cells ran. Jupyter interactive transport is therefore NOT VALIDATED here. This is an infrastructure limitation, not a passed kernel test. Code_Validation/fresh_process retains actual per-cell stdout, figures, hashes, timings and peak RSS.

Install using `python -m pip install -r Code_Validation/requirements.txt`. Use a course virtual environment on student machines. The dependency set was executed here; a fully isolated dependency installation and live Jupyter interaction remain local deployment checks. Kernel-based runner is included for a classroom machine that permits sockets.

## Frontend installation correction after K review
notebook==7.6.3 is installed and pinned in the course requirements, supplying the frontend required by `python -m notebook`. CLI version is checked without starting a server. This does not close the blocked live socket/interactive transport check or prove an isolated clean-machine installation. Instructor preparation additionally needs libarchive-c==5.3 plus system libarchive; see01_Datasets/requirements_preparation.txt.
