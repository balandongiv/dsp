"""Merge Astra's review into the draft, with the manager's decisions. Run once from the repository root."""
import json,re
from pathlib import Path
W=Path('slides/part4_signal_preprocessing/storyboard')
b=json.loads((W/'_work/draft_before_astra.json').read_text(encoding='utf8')); ev=json.loads((W/'_work/evidence_before_astra.json').read_text(encoding='utf8'))
S={s['id']:s for s in b['slides']}
REJECT={'why-baseline-subtraction':'Wording kept: the guideline, not the simulation, looks at the ST segment. Only the note that the drawing is ideal was added.',
 'why-error-or-event':'Kept: the interview does report the return with the same stars and the pulse interval. That test is the point of the subtopic.',
 'preprocessing-organisation':'Kept: the step names stay on this slide.',
 'why-duplicates':'The falling score is in the paper: 9 to 14 % lower accuracy without the copies. The number was added.'}
done={}
for n in range(9):
    for r in json.loads((W/f'astra_review/topic_{n}.json').read_text(encoding='utf8')):
        i=r['slide']
        if i not in S: continue
        if i in REJECT: done[i]=(r,'Rejected or changed',REJECT[i])
        elif r['new_row']: S[i].update(r['new_row']); done[i]=(r,'Accepted','Applied: '+', '.join(r['new_row']))
        else: done[i]=(r,'Kept','')
# remarks asked for by the lecturer stay on the opening slides
S['false-spikes']['text']=['Qantas 72, 2008: one sensor jumped from 2.1° to 50.6° and back.','Simulated average of two sensors: about 26°.','Spikes 1.2 seconds apart passed the check and the nose pitched down. At least 119 people were injured. Report: spikes. Weak step: outlier rejection (4.2, 4.4).']
S['unchecked-offset']['text'][2]='Report: calibration error, not detected. Missing: offset check (4.1, 4.5).'
S['ai-needs-checked-data']['text'][2]='Paper: sensor drift. Missing: drift compensation (4.2, 4.5).'
S['ozone-flag']['animation'][0]='Draw the empty ozone scale and fix the cutoff line at 180 DU, so that it stays in place for all later marks.'
S['why-five-steps']['animation'][0]='Show an empty ring for the working time of a person and lay five face-down cards beside it. [Text 1]'
S['why-baseline-subtraction']['talk'].append('The drawing shows an ideal subtraction. Real methods come close, not to perfection.')
d=S['why-duplicates']
d['text'][2]='Without the copies, the tested models lost 9 to 14% of their accuracy.'
d['animation'][2]='Replace the copied exam cards by new pictures. The score bar drops by about a tenth, and its old height stays as an outline. [Text 3]'
q=S['why-iqr']; q['text'][1]='The rule leaves them out when it sets the allowed range of scores.'
q['animation'][1]='Move the outside scores into a separate tray, then draw the range of the scores that remain. [Text 2]'
q['labels']=[x if x!='Star limits' else 'Range' for x in q['labels']]; q['visual']=q['visual'].replace('Star limits below.','A bracket for the range below.')
for e in ev:
    if e['id']=='E26':
        e['claim']+=' On a test set without duplicates the accuracy of the tested models fell by 9 to 14% relative to the original.'
    if e['id']=='E42': e['check_note']+=' It also reports human-made interference, the return at the same place among the stars and pulses 1 1/3 seconds apart.'
    if e['id']=='E40': e['check_note']='Section 422.162 read in the eCFR: it defines the outliers and leaves them out of the restricted range. Their removal before clustering is in section 422.166, seen only in a search extract, so it is not on the slide.'; e['claim']='US regulation defines outliers in the quality scores of health plans with quartile fences at 3 times the IQR and leaves them out when it sets the restricted range of the scores.'
# less repetition: the headline already asks "Why learn ...?", so the last line simply answers
for s in b['slides']:
    if s['kind']=='why' and s['text']:
        m=re.match(r'Learn it (because|so that|to) (.*)',s['text'][-1])
        if m: s['text'][-1]=(m[2][0].upper()+m[2][1:]) if m[1]=='because' else 'It helps '+('so that ' if m[1]=='so that' else 'to ')+m[2]
S['orbiter-units']['text'][2]='The software underestimated the push. Report: units. Missing: unit conversion (4.6).'
b.pop('item_relevance',None)
b['plan_changes'][-1].update(item='Lesson plan timings',proposed='No change proposed. The lecturer manages the time.',reason='Minutes in the storyboard are estimates only.')
b['review']=[dict(slide=i,philosophy='',verdict=r['verdict'],feedback=' '.join(x for x in ('Wording: '+r['wording'],'Animation: '+r['animation'],('Case: '+r['case']) if r['case'] else '') if x),decision=a,reason=t) for i,(r,a,t) in ((s['id'],done[s['id']]) for s in b['slides'])]
(W/'draft.json').write_text(json.dumps(b,ensure_ascii=False,indent=1),encoding='utf8'); (W/'evidence.json').write_text(json.dumps(ev,ensure_ascii=False,indent=1),encoding='utf8')
from collections import Counter; print(Counter(x[1] for x in done.values()))
