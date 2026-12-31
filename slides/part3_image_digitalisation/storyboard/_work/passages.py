"""Print passages around key words: passages.py "E2=word|word" ..."""
import re,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'.claude/skills/lecture-storyboard/scripts'))
from sources import saved,text_of
sys.stdout.reconfigure(encoding='utf-8')
F=Path(__file__).parent/'sources'
def one(a):
    k,p=a.split('=',1); s=saved(F,k)
    if not s: return f'## {k} none'
    t=re.sub(r'\s+',' ',text_of(s)[0]); out=[f'## {k} len={len(t)}']
    last=-999;n=0
    for m in re.finditer(p,t,re.I):
        if m.start()-last<350: continue
        out.append(' > '+t[max(0,m.start()-300):m.end()+420]); last=m.start(); n+=1
        if n==9: break
    return '\n'.join(out)
with ThreadPoolExecutor(8) as x: print('\n'.join(x.map(one,sys.argv[1:])))
