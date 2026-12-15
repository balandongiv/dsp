import json,sys,time,platform,contextlib,io
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy,pandas
path=Path(sys.argv[1]).resolve(); namespace={'__name__':'__main__'}
start=time.perf_counter(); output=io.StringIO(); count=0
with contextlib.redirect_stdout(output):
    for cell in json.loads(path.read_text())['cells']:
        if cell['cell_type']=='code':
            exec(compile(''.join(cell['source']),str(path)+f':code{count+1}','exec'),namespace)
            count+=1
for i,num in enumerate(plt.get_fignums()):
    plt.figure(num).savefig(path.parent/f'{path.stem}_Figure_{i+1}.png',dpi=120)
result=dict(notebook=path.name,code_cells=count,status='AUTHOR_CODE_CELLS_EXECUTED',runtime_seconds=time.perf_counter()-start,python=platform.python_version(),numpy=numpy.__version__,pandas=pandas.__version__,matplotlib=matplotlib.__version__,stdout=output.getvalue())
print(json.dumps(result,indent=2))
