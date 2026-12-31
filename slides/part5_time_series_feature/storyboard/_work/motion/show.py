"""show.py <topics...>: print what changed for reading: visual, steps, and text only when it differs from base.json"""
import json,sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf8'); H=Path(__file__).resolve().parent
b={s['id']:s for s in json.loads((H/'base.json').read_text('utf8'))['slides']}
for i,s in enumerate(json.loads((H.parent.parent/'draft.json').read_text('utf8'))['slides'],1):
    if str(s['topic']) not in sys.argv[1:] or s['kind'] in('cover','roadmap','outline'): continue
    o=b[s['id']]; print(f"\n## {i} {s['id']} ({s['kind']}) {s['headline']}")
    for k in('headline','text','labels','remember','controls','data'):
        if s.get(k)!=o.get(k): print(f'  NEW {k}:',s[k])
    print('  V:',s['visual']); [print(f'  {n}.',a) for n,a in enumerate(s['animation'],1)]
