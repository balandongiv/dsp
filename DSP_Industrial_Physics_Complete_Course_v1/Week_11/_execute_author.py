from pathlib import Path
import json, subprocess,sys,time,hashlib
p=Path(__file__).resolve().parent
results=[]
for name in ['Student_Notebook.ipynb','Lecturer_Notebook.ipynb']:
 nb=json.loads((p/name).read_text())
 source="import matplotlib\nmatplotlib.use('Agg')\n"+'\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
 script=p/('_run_'+name.replace('.ipynb','.py'));script.write_text(source)
 start=time.perf_counter();r=subprocess.run([sys.executable,str(script)],cwd=p,text=True,capture_output=True)
 results.append({'notebook':name,'sha256':hashlib.sha256((p/name).read_bytes()).hexdigest(),'seconds':time.perf_counter()-start,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'method':'fresh Python process, sequential code cells; not a Jupyter kernel'})
 script.unlink()
(p/'author_execution.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
assert all(x['returncode']==0 for x in results)
