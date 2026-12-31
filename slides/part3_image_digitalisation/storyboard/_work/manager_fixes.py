import json
from pathlib import Path
p=Path(__file__).parents[1]/'draft.json'; b=json.loads(p.read_text(encoding='utf-8')); S={s['id']:s for s in b['slides']}
def sub(i,f,a,c,n=None):
    v=S[i][f]
    if isinstance(v,list):
        assert sum(a in x for x in v)==1,(i,f,a); S[i][f]=[x.replace(a,c) for x in v]
    else: assert a in v,(i,f,a); S[i][f]=v.replace(a,c)
sub('why-images','headline','Why should I learn this?','Why should I learn about digital images?')
sub('stadium-cards','visual','three rows','four rows of four seats')
sub('stadium-cards','animation','three rows and four seat positions per row','four rows with four seats each')
S['why-volume']['headline']='Why learn volumes? Fewer people died of lung cancer after CT screening.'
sub('why-volume','text','US lung screening trial deaths per 100,000 person-years were','In a US trial, lung-cancer deaths per 100,000 person-years were')
sub('why-camera-detail','text','cover wider areas daily','cover wider areas about once a day')
sub('why-colour-coordinates','headline','A tomato sorter','A tomato camera')
S['leaf-mask-compromise']['remember']='Choose the cutoff in the gap between background and object levels. Then check the mask against the picture.'
S['leaf-mask-compromise']['talk'].append('No leaf code lies between 16 and 144. A cutoff of 100 would mark all 9 + 10 + 4 = 23 leaf squares and still leave the hole out.')
p.write_text(json.dumps(b,indent=1,ensure_ascii=False),encoding='utf-8')
print(b['relevance'],b.get('plan_changes'),b.get('no_source'))
import re
leaf=[[int(x) for x in r.split(',')] for r in S['images-as-signals']['data'].split(':',1)[1].strip(' .').split('/')]
f=[v for r in leaf for v in r]; print(sum(v>=100 for v in f),sum(v>=160 for v in f),{v:f.count(v) for v in set(f)})
