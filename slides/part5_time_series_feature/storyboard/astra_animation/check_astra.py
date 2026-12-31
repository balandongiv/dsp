"""Usage: check_astra.py <topic>. Compares topic_<n>.json with ../draft.json: fixed fields, marks, length, motion sentence."""
import json,re,sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf8')
H=Path(__file__).resolve().parent; n=int(sys.argv[1])
base=[s for s in json.loads((H.parent/'draft.json').read_text('utf8'))['slides'] if s['topic']==n]
new=json.loads((H/f'topic_{n}.json').read_text('utf8')); err=[]
if [s['id'] for s in base]!=[s['id'] for s in new]: err.append('ids or order differ')
FIX=['id','topic','kind','concept','stage','minutes','plan_refs','evidence','headline','text','remember']
seen={}
for b in base:
    s=next((x for x in new if x['id']==b['id']),None)
    if not s: continue
    e=lambda m: err.append(f"{b['id']}: {m}")
    for k in FIX:
        if s.get(k)!=b.get(k): e(f'fixed field {k} changed')
    if s['kind'] in('cover','roadmap','outline'): continue
    if not re.search(r'Moves: [^\n]+$',s['visual']): e('visual must end with a "Moves:" sentence')
    j=' '.join(s['animation']); marks=re.findall(r'\[Text (\d+)\]',j)
    if marks!=[str(i+1) for i in range(len(s['text']))]: e(f'marks {marks} for {len(s["text"])} text lines')
    if bool(s.get('remember'))!=('[Remember]' in s['animation'][-1]): e('[Remember] belongs in the last step, only when there is a remember line')
    if len(s['labels'])>6: e('more than 6 labels')
    w=len(' '.join([s['headline'],*s['text'],*s['labels'],s.get('remember','')]).split())
    if w>60: e(f'{w} words on screen')
    if s['kind']=='why' and 'Schematic' not in ' '.join(s['labels']): e('label Schematic missing')
    for a in s['animation']:
        if a in seen: e('step repeated from '+seen[a])
        seen[a]=b['id']
print('\n'.join(err)); print(len(err),'findings in',len(new),'slides')
