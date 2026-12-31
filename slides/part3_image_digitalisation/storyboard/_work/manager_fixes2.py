import json
from pathlib import Path
w=Path(__file__).parents[1]; p=w/'draft.json'; b=json.loads(p.read_text(encoding='utf-8')); s={x['id']:x for x in b['slides']}['why-camera-detail']
s['text']=['NASA’s fire maps use data at 30 m, 375 m or 1 km.','Landsat’s 30 m data cover a strip 185 km wide. The coarser sensors cover wider areas about once a day.']
a=s['animation'][0]; assert 'comparison date' in a
s['animation'][0]='Show a schematic map frame and place the three sensor names one above the other beside an empty distance ruler.'
b['relevance']['why']='Images now guide machines and doctors: in a Swedish trial AI-supported reading found 6.4 instead of 5.0 cancers per 1,000 women (E22), and camera-controlled sprayers saved 25% herbicide on average (E18). Each result depends on what the stored numbers still show.'
b['plan_changes']=[{'type':'correct','item':'3.4.1','current':'Spatial resolution.','proposed':'Choosing the spatial resolution for a task.','reason':'3.2.4 has the same name. The storyboard teaches 3.2.4 as what the camera can separate and 3.4.1 as how much detail a job needs, so two names would show the difference.','evidence':['E5']}]
p.write_text(json.dumps(b,indent=1,ensure_ascii=False),encoding='utf-8')
e=w/'evidence.json'; E=json.loads(e.read_text(encoding='utf-8'))
x=next(i for i in E if i['id']=='E31')
x['claim']='NASA describes active-fire data at 30 m (Landsat OLI, 185 km swath, full coverage every 8 days with two satellites), 375 m (VIIRS) and 1 km (MODIS), the last two with nearly daily global coverage.'
x['check_note']='Page read. The example map of 10 September 2022 shows only MODIS and Landsat, not VIIRS.'
e.write_text(json.dumps(E,indent=1,ensure_ascii=False),encoding='utf-8')
