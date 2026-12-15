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
s=f'''# Week 5 author review — v0.2

Status: AUTHOR CODE EXECUTED; NOTEBOOK KERNEL AND SPECIALIST REVIEW PENDING.
Canonical master v0.2; AUTHOR_BRIEF v0.2; remaining mapping documents v0.1. No peer approvals or quality scores claimed.

## Execution evidence
Fresh nbclient kernel execution was attempted but the kernel died before replying to kernel_info, with restricted local network interface discovery / Operation not permitted. This is an environment blocker, not a passed notebook-kernel test. As a fallback, each notebook's code cells were concatenated in original order and executed in separate fresh Python subprocesses with Agg plotting, from Week_05. Both passed all assertions and loaded the measured subset. Text logs are retained. Plot commands ran but were not visually reviewed here.

'''
s+='\n'.join(f'- {r}: all code cells passed in fresh subprocess, {t:.3f} s wall time.' for r,t in rows)
s+=f'\n\nPython {platform.python_version()}; NumPy {numpy.__version__}; SciPy {scipy.__version__}; Matplotlib {matplotlib.__version__}. Host timings are not student-machine benchmarks.\n'
s+='''
## Numerical and scientific self-checks
Exact known response [0,1,1,1,0,0], impulse identity, linear combination, full/valid lengths, valid causal slice, isolated-pulse centroid, M=9 peak attenuation, and constant-input startup all passed. Real data loaded as finite 1-D native-unit measurements; no acceleration or fault claim made. Source retrieval is documented centrally, not repeated or falsely claimed by this author.

## Substantive author revisions
1. Replaced naive peak-index delay interpretation with centroid of an isolated positive pulse. Plateau argmax is explicitly shown to be misleading in theory, notebook and Q4. Delay is not asserted for every arbitrary waveform peak.
2. Replaced unspecified measured trace with verified Paderborn K001 file provenance, nominal 64 kHz timing caveat, native-unit limitation and CC BY-NC attribution. All code cells then executed against the real strict loader. These are author corrections, not two independent specialist passes.

## Open gates
Independent F fresh-kernel execution (blocked here), visual plot review, D/G/C/J/I/H/K specialist reviews, and two substantive external review/revision passes remain required. No production approval, score or actual student-comprehension evidence is claimed. Absolute calibration remains unavailable; lesson guards the limitation. Classroom time is exactly 120 in the plan; feasibility still needs review/pilot.

## Anticipated student comprehension diagnostics for H
Five likely questions: Is h a recording or a model? Why does full output contain extra samples? Why does valid start at n=2? Why does smaller peak not prove smaller impact? What if the preceding input was not zero?
Three misconceptions: smoothing means accuracy; same means causal; centroid delay equals every peak delay.
Two difficult parts: n−k indexing and correctly timestamping cropped outputs.
Suggested improvements embedded: hand-sized voltage example before real data; explicit incomplete-history shading; predict before parameter change.
Short check: calculate y[2], mark its endpoint time, and give one condition invalidating an LTI model. Achievability judgement: plausible within 120 minutes with prepared environment and one parameter change; diagnostic only, not student-tested mastery.
'''
(p/'Review_Report.md').write_text(s)
