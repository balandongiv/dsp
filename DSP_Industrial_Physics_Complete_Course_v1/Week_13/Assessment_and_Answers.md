# H. Assessment and marking guide — 30 marks
All four CLOs are course outcomes; this lesson primarily assesses CLO2–4. Questions refer to the supplied numerical output and two plots in the notebook; they do not require memorising functions. Questions 1–3 are short conceptual, 4–5 interpretation, 6 industrial selection, 7 Python interpretation. Use 1–3 as quick in-class discussion, 4–7 as selective prompts within the 20-minute scenario; do not add a hidden full written test to the 120 minutes.

## Actual measured-result stimulus
At nominal 64 kHz, each recording yields sixteen complete 0.25 s windows after dropping trailing samples. RMS is locally demeaned and expressed in native amplitude. Crest factor is dimensionless.
|Recording|Role|Median RMS|Median crest|Flags at frozen q=6|
|---|---|---:|---:|---:|
|K001_1|Reference fitting|0.405310|9.876207|0/16|
|K001_2|Threshold selection|0.397826|9.563835|0/16|
|K001_3|Held-out labelled normal|0.403527|10.087808|0/16|
|KA01_1|Held-out artificially damaged|0.538386|6.903480|16/16|
|KA01_2|Held-out artificially damaged|0.532059|6.928154|16/16|
|KA01_3|Held-out artificially damaged|0.538200|7.075656|16/16|
Reference medians [0.40531025,9.87620743], raw MAD [0.00400423,0.8197928]. Calibration flags for q=3,4,6: 7,5,0. Alternative q=3, inspected after rule freezing, gives K001_3 four flags. These are actual author execution values, not idealised performance targets.

### 1. What changes if RMS is computed without local demeaning? (3 marks; CLO2; conceptual)
Answer: it includes offset as well as variation. Choose raw RMS when DC contributes to physical energy; choose demeaned RMS for the present variation question. Mark 1 for identifying offset, 1 for physical distinction, 1 for justified choice. No credit for claiming one is universally correct.

### 2. Does S=6 mean a six-standard-deviation event? What does zero MAD require? (3 marks; CLO4; conceptual)
Answer: no, raw median absolute deviation is not standard deviation or probability; scale conversion alone would still not establish a Gaussian tail model. Zero MAD makes this score unusable: halt and obtain suitable reference/tolerance with explicit justification. Mark 1 distance definition, 1 rejection of probabilistic meaning, 1 justified zero handling.

### 3. May you choose q using KA01_1 and then report KA01_1 detection performance? (3 marks; CLO2; conceptual)
Answer: it contaminates evaluation with tuning. Choose q using K001_2 only, freeze it, then evaluate untouched records. Mark 1 leakage, 1 valid assignment, 1 need for fresh data after retuning.

### 4. Interpret the two-feature plot using the table. Does damage necessarily increase crest factor? (5 marks; CLO4; results interpretation)
Answer: KA01 RMS medians are about .532–.538 versus .398–.405 for K001. Its crest medians are LOWER, about 6.90–7.08 versus 9.56–10.09. Higher variation can coincide with lower peak-to-RMS ratio. Neither proves field fault mechanism. Mark 1 correct RMS comparison, 1 correct crest direction, 1 denominator/shape reasoning, 1 measured-unit caveat, 1 specimen/state/diagnosis limitation. Students may quote values to available precision.

### 5. Interpret q sensitivity and normal false alarms. (5 marks; CLO4; results interpretation)
Using actual 0/16 normal flags at q=6 and 4/16 at q=3, calculate fractions and state whether q=3 is now independently validated.
Answer: 0% versus 25% observed labelled-normal window fractions; q=3 is exploratory test reuse. One normal recording and dependent windows prohibit an independent-machine population guarantee. Mark 1 each fraction, 1 test-reuse caveat, 1 dependence, 1 limited normal coverage. Do not award “100% deployment specificity.”

### 6. Industrial method-selection scenario (6 marks; CLO2/CLO4; evaluative)
A technician wants to apply q=6 to an uncalibrated pump vibration record acquired with a different accelerometer gain, variable motor speed and no healthy reference. Should the team use the screen to stop the pump? Select a defensible next measurement action.
Answer: do not transfer this threshold as a stop rule; RMS gain and speed/load differences confound baseline deviation. Obtain calibrated gain/mounting, matched-state repeated healthy/reference measurements, operating logs and corroborating inspection; then freeze a rule and evaluate fresh records. Coordinate with mechanical/instrumentation engineers and follow established safety procedures rather than a teaching threshold. Mark 2 feature/context confounds, 2 concrete measurement actions, 1 fresh validation, 1 distinction of screening from diagnosis. Merely naming another algorithm earns no selection credit.

### 7. Python interpretation (5 marks; CLO3; practical/mathematical)
For the controlled code `m=np.array([.40,10]); d=np.array([.01,1]); f=np.array([[.44,9],[.40,10]])`, compute `S=np.max(abs(f-m)/d,axis=1); flags=S>3`. Give outputs, dimensions and meaning. What check precedes division?
Answer: S approximately [4,0], flags [True,False]; each feature matrix row is a window, output length two; compare dimensionless feature deviations; d must be finite and non-negligible/positive. Mark 1 scores, 1 flags, 1 axis/shape, 1 units, 1 guard. Floating outputs near 4 are acceptable. Repeat reference test at q=4 using exact integer example in notebook for boundary policy, avoiding floating equality assumptions.

Rubric across tasks: correct physical choice and assumptions receive credit even when arithmetic is imperfect; unsupported diagnosis loses interpretation credit but not independently correct calculation credit. A runnable notebook alone earns no marks for explanation. CLO2 decisions, CLO3 execution/array interpretation, CLO4 limitations/evidence are separately evidenced; do not double-count the same sentence.
