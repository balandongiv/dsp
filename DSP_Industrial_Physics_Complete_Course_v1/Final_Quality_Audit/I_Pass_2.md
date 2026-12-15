# I — Independent assessment and constructive-alignment review, Pass 2

15 October 2026. Reviewer I re-read the actual corrected W06/W09/W11 Assessment_and_Answers files and then rechecked the observable outcomes, question stimuli/answers/marks and student response/parameter activities across all14 weeks. Canonical REVIEW_PROTOCOL, COURSE_MASTER, TOPIC_BOUNDARIES and Assessment_Blueprint remain the review basis. No weekly file was edited by I. This is a substantive static alignment review, not independent execution, an observed teaching trial or proof of student mastery.

## Correction recheck

| Previous finding | Actual correction inspected | Result |
|---|---|---|
| W06 Q5 PSD integral meaning | Answer now states 'an estimate of mean-square variation ... under the stated segmentation, windowing and detrending conventions'. | Closed; estimation/finite-record distinction preserved. |
| W09 Q5 coefficient support | Prompt now states finite support length101 and explicitly permits individual zero coefficients. | Closed; delay50 and startup100 remain correctly distinguished. |
| W11 Q4 provenance of score table | Opening now identifies an illustrative educational score table and states rounded scores are not a transcript of supplied execution. | Closed; actual plotted/printed measured-copy results remain separate evidence. |

## Fresh substantive completeness and alignment check

Question references are to each week's Assessment_and_Answers.md; notebook activities were checked in the actual Student_Notebook source. All statuses below are **acceptable for assessment alignment**. No unresolved critical, major or minor I finding remains.

| Week | Primary CLOs / observable outcomes | Outcome-to-evidence recheck and independent stimulus/marking check |
|---|---|---|
|01|1/2/4: explain chain; select objective; interpret trace|Q1/3 test measurement meaning, Q6 selects evidence-first investigation, Q4/5/7 interpret numerical/metadata limits. Notebook requires observation, alternative explanations and missing metadata after a real-trace zoom. Crop[.002,.005) retains[.1,−.1,0]; t[4]=.004s. Clear constructed-versus-measured distinction.30marks.|
|02|1/2/4: calculate/explain sampling; select acquisition; evaluate alias|Q1/2 assess timing/bound assumptions, Q6 acquisition choice, Q3/4/5/7 ambiguity and repair limits. Notebook changes tone and rate, plus measured decimation transfer.180Hz at200Hz and20Hz cosine are indistinguishable;120Hz aliases to80Hz. Industrial policy is explicit.30marks.|
|03|1/2/4: calculate bin width; select range/bits; evaluate limits|Q1/2 cover declared bin model, Q6 selects headroom/range, Q3–5/7 distinguish clipping/error/accuracy. Notebook asks for parameter prediction and measured requantisation caveat.40/4096=9.765625mV; required45.1V and≤15mV selects0–50V/12bit.30marks.|
|04|1/3/4: explain descriptors; apply local RMS; interpret variability|Q1–3 explanatory, Q7 applies/verifies identity, Q4–6 interpret offset/support. Notebook computes actual thirds and compares two supported windows.√10 and1V differ because mean3V;[0,0,2,0] with M2 gives[0,√2,√2]. Scenario demands goal-dependent descriptor selection.30marks.|
|05|1/3/4: explain LTI response; apply convolution; interpret effects|Q1–3 assess response/model/boundaries, Q7 requires executable alignment repair, Q4–6 evaluate peak, startup and goal-specific processing. Student changes M and explains model limits. N100/M3 gives full102/valid98; valid first endpoint.002s at1kHz.30marks.|
|06|1/2/3: explain spectra; select representation; apply FFT/Welch|Q1–3/5 test grid/scaling/estimation, Q6 selects representations and parameters, Q4/7 and notebook measured workflow provide applied convention checks. Student varies acquired duration and Welch support separately.2×160/32000=.01native peak; segment64000/16000=4Hz. Corrected PSD wording reviewed.30marks.|
|07|2/3/4: select support/hop; apply spectrogram; evaluate patterns|Q2/6 require justified settings, Q7 execution and unchanged support, Q1/3/4/5 interpretation. Student explicitly records one selected setting, observation and missing corroboration.256/16000=16ms; hop128/64 gives8/4ms, not halved window support;1249/2497 frames correct.30marks.|
|08|2/3/4: select scale/interior; apply CWT; compare interpretations|Q1/6 choose range, Q7 decodes implementation dimensions and scale conversion, Q2–5 qualify colour and edges. Actual same-excerpt CWT/STFT and parameter activity permit comparison without retaught transform derivation.64/64000×8=8ms conservative common margin; scales32→4ms after removing1–2kHz.30marks.|
|09|1/2/3: explain response/delay; select specification parameters; apply FIR|Q1–3/5 explain finite response and timing, Q4/6 assess requirements and changed physical goals, Q7 applies meaningful reference assertions. Student checks actual101-versus201-tap parameters, not API recall.50/64000=.78125ms; signed stop gain−54.691dB exceeds40dB attenuation requirement. Corrected support wording reviewed.30marks.|
|10|2/3/4: select SOS IIR; apply checks; evaluate FIR tradeoffs|Q1/3/6 choices, Q7 actual coefficient/response verification, Q2/4/5 evaluate stability and offline limitations. Notebook altered stop requirement explicitly requires new timing checks.40dB attenuation→.01amplitude ratio;1dB loss→.89125. Forward–backward doubles dB magnitude effect, not causal availability.30marks.|
|11|2/3/4: select preprocessing/search; apply signed timing; evaluate ambiguity|Q2/6 choices, Q1/7 and actual known-delay notebook support applied convention, Q3–5 evaluation. Student names leader and explains excluded true lag and uncertainty limits.−64lag at16kHz means y later4ms for stated argument order;100Hz peak ambiguity repeats every10ms. Corrected table provenance reviewed.30marks.|
|12|2/3/4: select clock/gap policy; apply summaries; interpret persistence|Q1/2/6 demand policy decisions, Q7 supplied rolling computation, Q3–5 interpretation. Student submits a sustained interval, coverage rule and qualified interpretation. [1,2,6,4] three-minute rule→[NaN,NaN,3,4]; centered mean's future support is explicit. Household transfer is not misrepresented as PV data.30marks.|
|13|2/3/4: select features/split; apply guarded score; evaluate flags|Q1/3/6 decisions, Q7 numeric implementation, Q2/4/5 score/plot/validation interpretation. Student explicitly calls q_alt exploratory after freeze.4/16=25% versus0/16=0% observed normal windows; neither is independent deployment specificity. Two features, clear measured table and finite/MAD guard.30marks.|
|14|2/3/4: select processing/no processing; apply metrics; evaluate preservation|Q2/6 choices, Q7 reference-error calculation, Q1/3/4/5 evaluation; student changes median width and defends decision with two metrics.√(.25/3)=.288675; median-erased event has undefined timing, not zero timing error. Lowest RMS and smallest reference error are different. Seven items total32marks; declared CLO2/3/4 allocation9/5/18 sums32.|

## Assessment-blueprint verification

- Instrument course points:20+25+20+35=100.
- CLO1:15+0+0+5=20; CLO2:5+0+15+10=30; CLO3:0+20+0+10=30; CLO4:0+5+5+10=20.
- Individual practical portfolio uses three selected entries W4/W6/W10, so guided code application receives stronger evidence than merely recognising a function. Outcome claims are appropriately 'apply a supplied workflow', not independent algorithm development.
- Integrated rubric5+10+10+10=35; every criterion has scientific evidence, partial/no-credit examples and a primary CLO. Method selection, reproducible calculation and evaluation are not collapsed into marks for attractive plots.
- Four CLOs only; every week has three observable targets and exactly three primary CLOs. Early explanation-heavy weeks and later selection/application/evaluation weeks form an intentional progression. Reinforcement of a fourth CLO is explicitly not counted as a fourth primary outcome.
- Each bank provides the requested3concept+2interpretation+1industrial selection+1Python task. Some conceptual items contain short arithmetic, which is appropriate given equation-meaning requirements; none depends primarily on memorising a function name or deriving a transform.
- Marking accepts scientifically defensible alternatives with stated assumptions and permits an inconclusive result/no processing. Numeric credit is separated from unsupported diagnostic interpretation. Unit conventions, latency, calibration and operating context materially affect marks.
- No extra compulsory seven-item test is hidden in a five-minute exit check; banks remain selectable. Proposed institutional assessment weights, course-credit workload and administration policy require programme confirmation before formal use; this is not a missing classroom activity or a claim that those policies were approved.

## Disposition

**I assessment-alignment gate: acceptable for teaching-pilot preparation; all Pass1 I findings closed.** No new correction or escalation required from I. Course release still depends on other specialist mandatory gates and the lead's integrated audit. Assessment adequacy is supported by the actual prompts and evidence requirements; successful student learning and120-minute empirical delivery remain untested until a real teaching pilot.
