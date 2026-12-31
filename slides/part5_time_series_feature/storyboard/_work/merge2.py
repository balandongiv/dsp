import json,shutil
from pathlib import Path
W=Path(__file__).parent; S=W.parent; p=S/"evidence.json"; src=W/"sources"; src.mkdir(exist_ok=True)
E={x["id"]:x for x in json.loads(p.read_text(encoding="utf-8"))}
R={x["id"]:x for x in json.loads((W/"evidence_round2.json").read_text(encoding="utf-8")) if x.get("url") and x["id"]>="E31" and len(x)>5}
def up(i,item,checked,quote,note,claim=None,idea=None,**kw):
    e=E.get(i) or R.get(i) or {"id":i}; E[i]=e
    e.update(checked=checked,quote=quote,check_note=note,**kw)
    if claim:e["claim"]=claim
    e["slide_idea"]=item+": "+(idea or e.get("slide_idea","").split(": ",1)[-1])
P="https://pmc.ncbi.nlm.nih.gov/articles/"
up("E1","5.4.2","yes","experimental data collected during gait (55 vs. 124 ms, p < 0.001)","Abstract and introduction read. Reference in the walking data was set by eye. Mean detection error of the start of a muscle burst.",url=P+"PMC2945630/")
up("E2","5.3.4","yes","r = 0.758–0.764","Abstract and method read. 3,387 adults. Reference: the 4 to 5 minute recording. r = 0.956 for 120 s stands in the same abstract. RMSSD agreed better in 10 s than SDNN.",who="Munoz and others",role="for",
 claim="In 3,387 adults (2015), the heartbeat feature SDNN from a 10 s window agreed only moderately with the 4 to 5 minute value (r about 0.76); a 120 s window agreed almost perfectly (r = 0.956).")
up("E3","5.7.5","yes","there is the possibility to generate an interrupt for every change in the result in the decision tree","Application note AN5392 Rev 5, first pages and feature table read. No accuracy given. The current of 1 to 2 µA in the Word report was not checked: do not show it.",
 source="AN5392 ISM330DHCX: Machine Learning Core",year=2022,url="https://www.st.com/resource/en/application_note/an5392-ism330dhcx-machine-learning-core-stmicroelectronics.pdf",
 claim="A motion sensor from STMicroelectronics calculates mean, variance, energy, peak-to-peak and zero crossings of a window inside the chip and feeds them to a decision tree, which can wake the processor.")
up("E4","5.2.1","yes","in the last phase of damage, the value of the peak factor may decrease","Introduction and results table read. Laboratory test. The paper says 'may'.",role="for",url=P+"PMC11281215/",who="Authors of the study in Sensors",
 claim="A 2024 laboratory study of 11 healthy and faulty bearings uses crest factor = peak / RMS as a bearing sign: it rises when the bearing deteriorates, and may fall in the last phase of damage.")
up("E5","5.8.1","yes","It distinctly appears at the initial fault stage while it decreases with the fault development","Introduction and results text read. Three bearings run to failure in the test data. 'It' = kurtosis.",role="for",url=P+"PMC3472819/",
 claim="In bearings run to failure (2012 study), kurtosis jumped at the first fault and then behaved badly as damage grew, while RMS found the first defect only with difficulty but grew steadily.")
up("E6","5.1.2","yes","the interval 1–2 s proves to provide the best trade-off between recognition speed and accuracy","Abstract, introduction and conclusion read. Body-worn sensors. Sliding windows were of questionable use for sporadic activities.",role="for",url=P+"PMC4029702/",
 claim="A 2014 study slid windows of many sizes over body-worn sensor data; windows of 1 to 2 s gave the best balance of speed and accuracy in recognising activities.")
up("E7","5.7.3","yes","fusing the state-of-the-art and novel features resulted in the best VM performance","Abstract and introduction read. State of the art = the features the factory already used.",role="for")
up("E8","OPENING","yes","foundation models often outperform traditional methods with minimal dataset-specific tuning","Abstract read. Forecasting, not diagnosis.")
up("E9","OPENING","partly","fine-tuned foundation models do not consistently yield substantially better results","Abstract only. Forecasting.")
up("E10","5.1.6","yes","the daily exposure limit value is 5 m/s 2 A(8)","Regulation 4 and Schedule 1 read; the Schedule defines the magnitude from root-mean-square acceleration in three directions. Applies in Great Britain; as originally made.",
 role="for",who="UK Government",source="The Control of Vibration at Work Regulations 2005, regulation 4",year=2005,type="regulation",url="https://www.legislation.gov.uk/uksi/2005/1093/regulation/4/made",
 claim="British law limits hand-arm vibration from tools by an RMS value: action from 2.5 m/s², limit 5 m/s², averaged over an 8-hour day.",idea="A legal limit that is an RMS value.")
up("E11","5.6.2","yes","the detection accuracy of the proposed method is as high as 98.10% for the measured data","Abstract and method read. Laboratory. Belongs to the whole chain, not to entropy alone.")
up("E12","5.5.3","yes","Willison amplitude and sample entropy features all provided significant improvement during dynamic contractions","Abstract only (Europe PMC). Only with fewer channels.",url="https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=ext_id:25570043&resultType=core&format=json",
 claim="In a 2014 comparison on several data sets, Willison amplitude improved the recognition of hand movements when few muscle channels were used and the arm was moving.")
E.pop("E13",None); E.pop("E14",None)
up("E15","5.1.7","yes","mean absolute value (MAV), number of zero crossings, waveform length (WL), and number of slope-sign changes","Methods and feature results read. No gain from MAV or log detector alone.",
 claim="A 2016 prosthesis study turned muscle signals into 200 ms windows and calculated features from them, among them the mean absolute value and the log detector.")
up("E16","5.1.8","yes","to avoid contamination by spike","Passage read: estimator median(|V|)/0.6745 on five 1 s chunks.")
up("E17","5.6.1","partly","this method can provide fault warning about 10 minutes in advance without generating false warnings for vehicles without faults","Abstract only. Number of vehicles not given there.")
E.pop("E20",None)
up("E31","5.1.3","yes","a tropical cyclone in which the maximum sustained surface wind (using the U.S. 1-minute average) is 64 kt","Glossary read. The case shows the mean; the link to the median is ours.",who="US National Hurricane Center",source="Glossary of NHC Terms",year="undated",type="official page",role="for",url="https://www.nhc.noaa.gov/aboutgloss.shtml",
 claim="A storm is called a hurricane when the wind averaged over 1 minute reaches 64 knots (119 km/h); a short gust does not decide.",idea="A mean over a window decides the name of a storm.")
up("E32","5.1.5","yes","its peak acceleration of 1.17g is possibly the largest peak acceleration ever recorded in the world","Passage read. As known in 1990 or before. The derived 0.4 g is a calculation that removes the effect of the local ridge.",
 claim="At Pacoima Dam in the 1971 San Fernando earthquake one instrument recorded a peak acceleration of 1.17 g; after removing the effect of the local ridge, a calculation gave only 0.4 g.")
up("E33","5.2.2","yes","SF emerges as the most robust parameter for effective monitoring procedures","Used from the motor study: abstract, definitions of CF, IF, SF and clearance factor, results read. Ultrasound; values hold for these machines. The authors warn against one limit for all machines.",
 who="Mobki and others",source="Statistical and sensitivity analysis of ultrasound signals for effective condition monitoring of electro-motors",year=2024,type="paper",role="for",url=E["E59"]["url"],
 claim="In a 2024 ultrasound study of industrial motors, shape factor reacted least to stray impulses. It was 1.25 to 1.27 for a healthy motor and above 1.3 in the critical state.",idea="Shape factor of real motors.")
E.pop("E59",None)
up("E34","5.3.1","yes","surfaces with the same","Abstract and introduction read. Ra, Rq = average and RMS roughness. The effect on friction was a tendency. A surface profile is a signal over distance, not time.",
 who="Ba and others, Materials Research",source="Investigation of the effects of skewness Rsk and kurtosis Rku on tribological behavior",year=2021,url="https://scielo.br/j/mr/a/ZNjNwW3VMVSh3n83KzjF7ww/?lang=en",
 claim="In a 2021 test, steel surfaces with the same average and RMS roughness could still be told apart by skewness, and skewness tended to go with lower friction.",idea="Same RMS, other lean.")
up("E35","5.4.1","partly","by robustly detecting zero crossing information of speech with adaptively controlled thresholds","Abstract only. Used together with the direction of the talker, not alone.")
up("E36","5.1.1","yes","Scoring of sleep stages is usually done on an epoch-by-epoch basis, with a 30-second length used as a standard","Passages on scoring read in a copy of the WHO document.",who="World Health Organization, Europe",type="other",
 claim="Sleep recordings are judged in fixed windows of 30 s: each window gets the sleep stage that fills more than half of it.")
up("E37","5.1.4","yes","a SDNN ≤ 17ms was associated with a greater risk of death","Abstract read. Small cohort, association, wide interval (1.4 to 28). 20-minute recording. Never say that SDNN predicts the death of one patient.",
 claim="In a 2017 study of sepsis patients, a low standard deviation of the heartbeat intervals (17 ms or less in a 20-minute recording) went with a higher risk of death.")
up("E38","5.2.3","yes","causing it to look very different from the accurately recorded signal on the strong-motion sensor","Page read. Magnitude 7.1, 2018. The page reports no crest factor: that link is ours.",type="official page")
up("E39","5.4.3","yes","known as Hjorth parameters","Methods read. Hjorth features were 3 of 13 per channel; their own share is not isolated.",url=P+"PMC10747117/")
up("E40","5.6.3","yes","can be estimated in real-time by using autocorrelation procedure","Abstract and method read. Five patients with Parkinson's disease and five healthy young adults: age differs too.",url=P+"PMC3231731/",
 claim="A sensor at the waist measured step regularity during walking with autocorrelation; the values differed between five Parkinson's patients and five young healthy adults (2011).")
def new(i,item,**k): E[i]=dict(id=i,claim="",role="for",who="",source="",year=0,type="paper",url="",quote="",slide_idea="",checked="",check_note=""); up(i,item,**k)
new("E41","5.5.1",checked="yes",quote="In terms of robustness to noise, the best features were WL",note="Abstract and limitations read. 10 subjects.",who="Authors of the study in Sensors",source="Estimation of Respiratory Effort Through Diaphragmatic Electromyography Features",year=2025,url=P+"PMC12431343/",
 claim="In a 2025 study with 10 sleepers, waveform length of the breathing muscle signal followed breathing effort (R above 0.6) and was among the features that suffered least from noise.",idea="A path length that follows breathing effort.")
new("E42","5.5.2",checked="yes",quote="recognition accuracy for five discrete commands reached an average of 90.0%",note="Abstract, introduction and participants read. Three healthy participants. SSC used with RMS and peak, not alone.",who="Authors of the study in Sensors",source="Rectus Femoris and Gastrocnemius EMG Driven Cheonjiin Speller for Korean Text Input",year=2025,url=P+"PMC12694485/",
 claim="In 2025 three healthy people typed Korean text with their leg muscles: RMS, slope sign changes and peak were enough to recognise five commands with 90 % accuracy on average.",idea="Typing with leg muscles.")
new("E43","5.7.4",checked="yes",quote="This dataset includes a healthy motor, rotor unbalance, rotor misalignment",note="Abstract and tables read. A data set: it reports no diagnosis and no features. Two loads, constant and variable speed.",who="University of Ottawa",source="University of Ottawa constant and variable speed electric motor vibration and acoustic fault signature dataset",year=2024,url=P+"PMC11636780/",
 claim="Researchers in Ottawa recorded the vibration and sound of a healthy electric motor and of motors with seven kinds of faults on one test rig, so that others can compare them.",idea="Healthy and faulty motors side by side.")
files={"E1":"r2/E1.html","E3":"r2/E3.pdf","E4":"r2/E4.html","E5":"r2/E5.html","E6":"r2/E6.html","E10":"r2/hav.html","E12":"r2/E12.html","E31":"r2/E31b.html","E32":"r2/E32.pdf","E33":"cand/motor40.pdf","E34":"r2/sci.html","E35":"r2/E35.html","E36":"r2/E36.pdf","E37":"r2/E37.html","E38":"r2/E38.html","E39":"r2/E39.html","E40":"r2/E40.html","E41":"r2/wl.html","E42":"r2/ssc.html","E43":"r2/ott.html","E50":"cand/power.html","E51":"cand/noise2.html","E52":"cand/mie.html","E53":"cand/tsfm.html","E54":"cand/leak.html","E55":"cand/smap23.pdf","E56":"cand/jssm.html","E57":"cand/hees.html","E58":"cand/fusion.pdf","E60":"cand/teich.pdf","E61":"cand/abonyi.html","E62":"cand/amt.pdf"}
for i,f in files.items():
    for old in src.glob(i+".*"): old.unlink()
    shutil.copy(W/f, src/(i+Path(f).suffix))
L=sorted(E.values(),key=lambda e:int(e["id"][1:])); p.write_text(json.dumps(L,indent=1,ensure_ascii=False),encoding="utf-8")
import collections
c=collections.Counter(e["slide_idea"].split(":")[0] for e in L); print(len(L),c); print("urls twice",[u for u,n in collections.Counter(e["url"] for e in L).items() if n>1])
