"""Execute every notebook cell in its own notebook-specific fresh Python process.

Explicit alternative to socket-blocked Jupyter. Does not certify Jupyter transport.
Saves executed code, stdout, per-cell outputs/figures, runtime and peak process RSS.
"""
from pathlib import Path
import os,sys,json,time,subprocess,hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Code_Validation'/'fresh_process'; OUT.mkdir(exist_ok=True)
CHILD=r'''
import os,sys,json,time,traceback,io,contextlib,resource,hashlib
from pathlib import Path
import nbformat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
p=Path(sys.argv[1]); destination=Path(sys.argv[2]); os.chdir(p.parent)
nb=nbformat.read(p,as_version=4)
# Ensure structural validity without generating warnings about optional old IDs.
for i,c in enumerate(nb.cells): c.setdefault('id',f'cell-{i:03}')
nbformat.validate(nb)
shell=InteractiveShell.instance(); shell.user_ns.update({'__name__':'__main__','display':__import__('IPython.display',fromlist=['display']).display})
records=[]; start=time.perf_counter(); figs=[]; status='PASS'
for i,cell in enumerate(nb.cells):
 if cell.cell_type!='code': continue
 before=set(plt.get_fignums()); tick=time.perf_counter()
 with capture_output(display=True) as captured:
  result=shell.run_cell(cell.source,store_history=False)
 outputs=[]
 if captured.stdout: outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
 if captured.stderr: outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
 for output in captured.outputs:
  outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
 # In Agg, explicit show may not emit rich images. Retain all current figures once per cell.
 import base64
 for number in plt.get_fignums():
  fig=plt.figure(number); buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=110,bbox_inches='tight')
  raw=buf.getvalue(); name=f'{p.parent.name}_{p.stem}_cell{i:02}_fig{number}.png'
  (destination.parent/name).write_bytes(raw); figs.append(name)
  outputs.append(nbformat.v4.new_output('display_data',data={'image/png':base64.b64encode(raw).decode()},metadata={}))
 plt.close('all')
 cell['outputs']=outputs; cell['execution_count']=len(records)+1
 error=result.error_before_exec or result.error_in_exec
 records.append({'cell':i,'runtime_seconds':round(time.perf_counter()-tick,5),'status':'FAIL' if error else 'PASS','stdout':captured.stdout,'stderr':captured.stderr})
 if error:
  status='FAIL'; records[-1]['error']=repr(error); break
nbformat.write(nb,destination)
report={'status':status,'mode':'fresh Python process; IPython cell execution; no Jupyter transport',
 'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
 'runtime_seconds':round(time.perf_counter()-start,3),'peak_rss_mib':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2),
 'cells':records,'figures':figs}
destination.with_suffix('.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ['cells','figures']}))
sys.exit(0 if status=='PASS' else 1)
'''

weeks=sys.argv[1:] or [f'{i:02}' for i in range(1,15)]
results=[]
for week in weeks:
 for role in ['Lecturer','Student']:
  p=ROOT/f'Week_{week}'/f'{role}_Notebook.ipynb'; dest=OUT/f'Week_{week}_{role}.ipynb'
  env=os.environ.copy(); env.update(MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
  tick=time.perf_counter()
  try:
   r=subprocess.run([sys.executable,'-c',CHILD,str(p),str(dest)],capture_output=True,text=True,timeout=180,env=env)
   record={'week':int(week),'role':role,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'elapsed_seconds':round(time.perf_counter()-tick,3)}
  except Exception as e: record={'week':int(week),'role':role,'returncode':-1,'error':repr(e)}
  results.append(record); print(json.dumps(record),flush=True)
 (OUT/f'batch_week_{week}.json').write_text(json.dumps(results[-2:],indent=2))
sys.exit(0 if all(r['returncode']==0 for r in results) else 1)
