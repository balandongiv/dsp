"""Independently execute student and lecturer notebooks in fresh Python kernels.

Usage: python Code_Validation/execute_notebooks.py [01 02 ...]
Executed copies go to Code_Validation/executed; original teaching files stay clean.
"""
from pathlib import Path
import sys,json,time,platform,importlib,traceback,hashlib,os
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Code_Validation'/'executed'; OUT.mkdir(exist_ok=True)
versions={'python':platform.python_version()}
for name in ['numpy','scipy','pandas','matplotlib','pywt','nbformat','nbclient','ipykernel']:
    versions[name]=getattr(importlib.import_module(name),'__version__','unknown')
weeks=sys.argv[1:] or [f'{i:02}' for i in range(1,15)]
results=[]
for week in weeks:
    for role in ['Lecturer','Student']:
        p=ROOT/f'Week_{week}'/f'{role}_Notebook.ipynb'
        started=time.perf_counter()
        record={'week':int(week),'role':role,'file':str(p.relative_to(ROOT)),
                'started_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
        try:
            raw=p.read_bytes(); record['sha256']=hashlib.sha256(raw).hexdigest()
            nb=nbformat.read(p,as_version=4); nbformat.validate(nb)
            # Each fresh kernel starts in that week's directory; helper root detection must work.
            client=NotebookClient(nb,timeout=180,kernel_name='python3',
                                  resources={'metadata':{'path':str(p.parent)}},
                                  allow_errors=False,record_timing=True)
            client.execute()
            nbformat.write(nb,OUT/f'Week_{week}_{role}.ipynb')
            record.update(status='PASS',code_cells=sum(c.cell_type=='code' for c in nb.cells),
                          output_count=sum(len(c.get('outputs',[])) for c in nb.cells if c.cell_type=='code'),
                          warnings=[o.get('text','') for c in nb.cells for o in c.get('outputs',[]) if o.get('name')=='stderr'])
        except Exception:
            record.update(status='FAIL',error=traceback.format_exc())
        record['runtime_seconds']=round(time.perf_counter()-started,3)
        results.append(record)
        print(json.dumps({k:v for k,v in record.items() if k not in ['warnings','error']}),flush=True)
        (ROOT/'Code_Validation'/f'execution_{week}.json').write_text(json.dumps({'environment':versions,'results':[r for r in results if r['week']==int(week)]},indent=2))
if any(r['status']!='PASS' for r in results): sys.exit(1)
