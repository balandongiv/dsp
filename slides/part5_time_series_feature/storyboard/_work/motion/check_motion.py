"""Compare the motion rewrite with base.json. Usage: check_motion.py [topic]  (no topic: checks ../../draft.json)"""
import json,re,sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf8')
H=Path(__file__).resolve().parent
base=json.loads((H/'base.json').read_text('utf8'))['slides']
if len(sys.argv)>1:
    n=int(sys.argv[1]); base=[s for s in base if s['topic']==n]; new=json.loads((H/f'topic_{n}.json').read_text('utf8'))
else: new=json.loads((H.parent.parent/'draft.json').read_text('utf8'))['slides']
if isinstance(new,dict): new=new['slides']
err=[]; E=lambda i,m: err.append(f'{i}: {m}')
if [s['id'] for s in base]!=[s['id'] for s in new]: E('ALL','ids or order differ')
FREE={'cover','roadmap','outline'}
LOCK=['id','topic','kind','concept','stage','plan_refs','evidence','minutes']
nums=lambda s:set(re.findall(r'\d+(?:[.,]\d+)*',' '.join([s['headline'],*s['text']])))
seen={}
B={s['id']:s for s in base}
for s in new:
    b=B.get(s['id'])
    if not b: continue
    for k in LOCK:
        if s.get(k)!=b.get(k): E(s['id'],f'locked field {k} changed')
    if s['kind'] in FREE:
        if s!=b: E(s['id'],'structure slide must stay as it is')
        continue
    lost=nums(b)-nums(s)
    if lost: E(s['id'],f'numbers gone from the screen: {sorted(lost)}')
    added=nums(s)-nums(b)-set(re.findall(r'\d+(?:[.,]\d+)*',json.dumps(b,ensure_ascii=False)))
    if added: E(s['id'],f'new numbers, justify or remove: {sorted(added)}')
    m=re.search(r'Moves: [^\n]+$',s['visual'])
    if not m: E(s['id'],'visual does not end with a "Moves:" sentence')
    elif m.group(0) in seen: E(s['id'],f'same Moves sentence as {seen[m.group(0)]}')
    else: seen[m.group(0)]=s['id']
    if s['animation']==b['animation']: E(s['id'],'animation unchanged')
    if s['kind']=='why' and 'Schematic' not in ' '.join(s['labels']): E(s['id'],'label Schematic missing')
    for a in s['animation']:
        t=re.sub(r'\[.*?\]','',a).strip()
        if len(t.split())<9: E(s['id'],f'step too thin: {t}')
        if t in seen: E(s['id'],f'step repeated from {seen[t]}')
        seen[t]=s['id']
print('\n'.join(err)); print(len(err),'findings in',len(new),'slides')
