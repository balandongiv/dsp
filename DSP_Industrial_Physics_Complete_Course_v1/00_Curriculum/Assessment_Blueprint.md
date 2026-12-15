# Recommended assessment blueprint — development v0.2
Only CLO1–CLO4 are used. Weekly seven-question banks are formative/selectable; assigning every bank as extra homework is not required. All weekly exit checks and in-class interpretation tasks fit the 120-minute plan. Formal assessment weights below are a coherent proposal pending programme policy, not an assertion of an approved institutional assessment scheme.

| Instrument | Course points | CLO1 | CLO2 | CLO3 | CLO4 | When / evidence |
|---|---:|---:|---:|---:|---:|---|
| Individual acquisition/concept checks | 20 | 15 | 5 | 0 | 0 | W2–6: short calculations plus explanation of sampling, resolution, RMS, convolution assumptions and spectral units |
| Individual practical portfolio, three selected entries | 25 | 0 | 0 | 20 | 5 | W4, W6 and W10: code, controlled-reference assertions, readable plots, units and interpretation |
| Individual method-selection/interpretation test | 20 | 0 | 15 | 0 | 5 | After W11: unfamiliar sensor scenarios, provided graphs/metadata, choose and defend methods/parameters |
| Integrated supplied-data investigation | 35 | 5 | 10 | 10 | 10 | Final course stage: one manageable measurement question, reproducible Python and defensible limitations |
| Total | 100 | 20 | 30 | 30 | 20 | Values are course percentage points, not within-instrument percentages |

## Integrated investigation brief
Choose one supplied prepared measurement excerpt and one physical question: compare two filter settings for a specified transient-preservation requirement; localise intermittent acoustic activity with an appropriate time–frequency representation; or screen held-out vibration recordings with a small baseline feature set. The learner must justify a selected route, not run every technique from fourteen weeks. State measurement provenance, unit/calibration limits, nominal timing assumptions and operating state. Use one controlled reference to verify the selected computation, then analyse measured data. Submit a restartable notebook and a concise technical decision note (suggested maximum 1,000 words), including at most four essential figures. Identify one observation, one plausible explanation and one corroborating measurement needed before a diagnosis.

Do not treat healthy/damaged labels from a single test rig as independent-machine validation. Do not report false-positive rates without trustworthy held-out negative labels; do not call the preserved original measurement physically noise-free. A scientifically justified decision not to filter or not to diagnose can earn full evaluation credit.

## Integrated rubric (35 course points)
| Criterion | Points | Full-credit evidence | Partial / no-credit examples |
|---|---:|---|---|
| Explain principles (CLO1) | 5 | Correct relevant equation/model, symbols/units and one consequential assumption | Formula copied without meaning: partial; incorrect bandwidth or unit claim: no credit for that element |
| Select methods/parameters (CLO2) | 10 | Choice matches question, event timescale/bandwidth, available metadata and causal/offline constraints; alternative considered | Default settings with no rationale: limited credit; using slow averages to infer mains harmonics: no credit for selection |
| Apply reproducibly (CLO3) | 10 | Local data loading, successful reference assertion, correct scaling/axes/lag/processing, runnable sequence | A plot screenshot without reproducible calculation: limited credit; fabricated outputs: no credit for implementation |
| Interpret/evaluate (CLO4) | 10 | Results linked to physics, quantified uncertainty/distortion where defensible, operating confounds and corroboration identified | “Peak proves fault” or “smoother means accurate”: no diagnostic credit; transparent inconclusive finding can score fully |

## Individual evidence and workload
Require a short annotated prediction before executing code and a short parameter-change explanation afterwards. Where permitted by institutional policy, a brief individual explanation can verify ownership and understanding; do not grade memorised function names. Collaboration/AI-use rules must be set by the programme before formal administration. Independent assessment preparation is separate from the 28 contact hours; estimate and approve its hours when course credits and institutional workload rules are known. No additional compulsory programming lab is assumed here.
