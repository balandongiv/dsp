import json,re,glob
P='slides/part5_time_series_feature/storyboard/'
L=lambda f:json.load(open(P+f,encoding='utf8'))
def W(o,f): json.dump(o,open(P+f,'w',encoding='utf8'),ensure_ascii=False,indent=1)
d=L('draft.json'); S={s['id']:s for s in d['slides']}
assert 'pattern-definition' not in S
new=dict(topic=1,id='feature-definition',kind='definition',concept='windows',stage='Understand',format='S',minutes=1.5,
 headline='A feature is one number that describes a chosen property of a window.',
 text=['Samples 3 to 6 hold 0, 4, 4, 0 m/s².','Largest reading: 4 m/s². It does not say when the event came.'],
 labels=['Sample index','Acceleration m/s²','Feature'],
 visual='The eight stems of the event example on −1 to 4 m/s², axis 1–8, with the solid frame on samples 3–6. Right of the plot, an empty tag headed Feature.',
 animation=['Rest the solid frame on samples three to six and copy its four readings into a row beside the plot. [Text 1]',
  'Compare the four copies on one ruler, then send the tallest height into the tag as the number 4. [Text 2]',
  'Fade the sample positions behind the tag until only the number stays bright, with the stems still faintly visible. [Remember]'],
 controls='',data='synthetic: same two-sample event',
 rationale='Students need the central word of the lecture before they meet the first feature, and this window already lies on the screen. The fading positions show at once what a feature leaves out.',
 talk=['The property comes first: here we asked how large the readings get.','A different question gives a different feature from the same four samples.','A person or a small chip can compare one number much faster than a whole record.','Keep the record, because the number has lost the timing.'],
 plan_refs=['5.1.2','LO1'],evidence=[],remember='A feature describes one property of a window and drops the rest. Keep the source record.')
pat=dict(S['feature-definition'],id='pattern-definition',headline='A diagnostic pattern compares several features with a healthy baseline.',
 text=['Ratio to healthy = value now ÷ healthy value.','Early fault: RMS 2.28 ÷ 1.81 = 1.3. K 8.3 ÷ 2.97 = 2.8. Crest factor 7.2 ÷ 3.5 = 2.1.'],
 labels=['RMS','K','Crest factor','Healthy = 1'],
 visual='Three vertical bars for RMS, K and crest factor on one ratio axis from 0 to 3, with a dashed line at 1 marked Healthy.',
 animation=['Draw the dashed healthy line at one and let all three bars rise exactly to it.','Place each early-fault value over its healthy value as a fraction beneath its own bar. [Text 1]',
  'Stretch the bars to 1.3, 2.8 and 2.1 and link their tops, so the uneven shape stands out against the flat healthy line. [Text 2] [Remember]'],
 data='synthetic: shared healthy and early-fault motor records',
 rationale='Dividing by the healthy value puts features with different units on one axis, so students see a shape rather than three unrelated numbers.',
 talk=['RMS has a unit; K and crest factor have none. The ratios can share one axis.','The level hardly moved, while the two impact measures more than doubled.','These are simulated records. The ratios are no alarm limits.'],
 plan_refs=['5.7.2','LO2'],remember='Read which features moved together, relative to the same machine when healthy.')
out=[]
for s in d['slides']:
    out.append(pat if s['id']=='feature-definition' else s)
    if s['id']=='moving-window-signal': out.append(new)
d['slides']=out
S['why-averaging']['headline']='Why check averaging? Long sunlight averages understated fast changes.'
S['skewness-signal']['data']='synthetic: shared A, B, C and one-sided cap on B'
for t in d['terms']:
    if t['term']=='feature': t.update(meaning='One number that describes a chosen property of a window.',maths='Example: largest reading = max of the samples in the window.',example='Samples 0, 4, 4, 0 m/s² give the feature 4 m/s².')
W(d,'draft.json')
raw=L('evidence.json'); e=raw if isinstance(raw,list) else raw.get('evidence',raw.get('entries'))
for x in e:
    if re.match('Authors of|Study authors',x['who']):
        g=glob.glob(P+'_work/sources/'+x['id']+'.html')
        a=re.findall(r'citation_author"\s+content="([^"]+)',open(g[0],encoding='utf8',errors='ignore').read()) if g else []
        if a:
            f=a[0].strip(); f=f.split(',')[0] if ',' in f else re.sub(r'^.*?\b((?:van |de |da |di )?\S+)$',r'\1',f); x['who']=f+' and others'
        print(x['id'],x['who'])
W(raw,'evidence.json')
