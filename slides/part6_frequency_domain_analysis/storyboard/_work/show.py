"""show.py <file> <from> <to>: compact rows for reading."""
import json,sys
d=json.load(open(sys.argv[1],encoding='utf8'));a,b=int(sys.argv[2]),int(sys.argv[3])
for n,s in enumerate(d['slides'],1):
    if a<=n<=b:
        print(f"\n#{n} {s['id']} [{s['kind']}] {s['headline']} | {' / '.join(s['text'])} | L: {', '.join(s['labels'])} | R: {s.get('remember','')} | {','.join(s['plan_refs'])} {','.join(s['evidence'])}")
        print('V:',s['visual'])
        for i,x in enumerate(s['animation'],1): print(i,x)
        if s['controls']: print('C:',s['controls'])
        print('T:',' | '.join(s['talk']))
