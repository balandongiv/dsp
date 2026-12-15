from pathlib import Path
import json, time, platform, subprocess, sys
import numpy,matplotlib,scipy
p=Path(__file__).resolve().parent
rows=[]
for role in ['Lecturer','Student']:
 nb=json.loads((p/f'{role}_Notebook.ipynb').read_text())
 code="import matplotlib\nmatplotlib.use('Agg')\n"+'\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
 t=time.perf_counter();r=subprocess.run([sys.executable,'-c',code],cwd=p,capture_output=True,text=True)
 elapsed=time.perf_counter()-t
 (p/f'{role}_Execution.txt').write_text(r.stdout+r.stderr)
 assert r.returncode==0,r.stderr
 print(role,elapsed,r.stdout[-700:]);rows.append((role,elapsed))
s='# Week10 author code verification\n\nFresh-process code execution passed for both notebooks; notebook kernel execution remains blocked centrally by sandbox networking. These are not independent peer approvals.\n\n'
s+='\n'.join(f'- {r}: {t:.3f}s, all assertions passed.' for r,t in rows)
s+=f'\n\nPython {platform.python_version()}, NumPy {numpy.__version__}, SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}. Host-specific timing, not a hardware deployment benchmark.\n'
(p/'Review_Report.md').write_text(s)
