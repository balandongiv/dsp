import json,sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf8')
a,b=int(sys.argv[1]),int(sys.argv[2])
for n,s in enumerate(json.loads((Path(__file__).parents[1]/'draft.json').read_text(encoding='utf8'))['slides'],1):
    if a<=n<=b and s['kind']!='outline':
        print(f"\n#{n} {s['id']} [{s['kind']}] {s['headline']} | {' / '.join(s['text'])} | L: {', '.join(s['labels'])} | R: {s.get('remember','')}\n V: {s['visual']}")
        for x in s['animation']: print(' -',x)
        if s['controls']: print(' C:',s['controls'])
