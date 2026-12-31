import sys,re; sys.path.insert(0,r'C:/Users/balan/orca/dsp/.claude/skills/lecture-storyboard/scripts')
from pathlib import Path; from sources import text_of
sys.stdout.reconfigure(encoding='utf-8')
p,pat=sys.argv[1:3]; n=int(sys.argv[3]) if len(sys.argv)>3 else 8
t=re.sub(r'\s+',' ',text_of(Path(p))[0]); print('=====',p,len(t))
last=-999
for m in re.finditer(pat,t,re.I):
    if m.start()-last<300: continue
    last=m.start(); print('..',t[max(0,last-200):last+260]); n-=1
    if n<=0: break
