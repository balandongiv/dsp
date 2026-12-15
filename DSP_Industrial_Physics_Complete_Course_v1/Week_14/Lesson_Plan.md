# Week 14 — Signal enhancement and denoising techniques
Version 0.2; author B14; canonical COURSE_MASTER v0.2 and map, alignment, boundaries, review log v0.1 plus approved development amendment read. One investigation: **Should we smooth this vibration record before retaining excursion indicators?**

## A. Overview and measurable outcomes
After this lesson students can:
1. Select a supplied FIR or short median window, or retain the input, against an explicit preservation requirement (CLO2).
2. Apply both supplied workflows and calculate reference-relative error and feature retention in Python (CLO3).
3. Evaluate noise suppression against amplitude, timing and transient losses, explaining the reference limitation (CLO4).
Three primary CLOs only. Prerequisites: W4 amplitude/RMS; W9 FIR response/delay; W10 offline/causal distinction; W13 baseline thresholds. No elective is assumed already completed. This is a synthesis/evaluation lesson, not filter-design repetition.

## Content index A–J
A and D: this file. B and C: Industrial_Applications.md. E: Theory_and_Equations.md. F: both notebooks plus Lecturer_Notes.md. G: Lecturer_Notes.md dataset record. H: Assessment_and_Answers.md. I and J: Lecturer_Notes.md. Review_Report records author checks and outstanding peer gates.

## D. Exactly 120 minutes, inclusive Python
| Minutes | Lecturer and student actions | Principles, example and equation | Output, question, misconception and evidence |
|---|---|---|---|
|0–10 (10)|Lecturer presents the measured healthy test-rig vibration and asks what deserves preservation. Students distinguish measurement, added contamination and diagnosis.|Paderborn trace, native amplitude; reference is recorded original, not noise-free physics.|Write one preservation objective. Ask: does a smoother graph establish accuracy? Misconception: all fast fluctuations are noise. Evidence: students name corroboration needed.|
|10–25 (15)|Lecturer retrieves W9 delay, supplies fixed FIR, introduces an odd-window median through sorting five numbers. Students predict removal of an isolated impulse.|Median is nonlinear; reuse FIR101,3500Hz at64kHz. No filter design. Median3/7 are two settings of one new method.|Hand median result. Ask: can the same rule erase a useful impact? Misconception: spikes always mean interference. Evidence: students describe two physically different origins with identical traces.|
|25–40 (15)|Students calculate RMSE and peak-retention ratios for supplied small arrays; lecturer distinguishes reference error from true SNR and explains interior/delay alignment.|Core: reference-relative RMSE and local excursion retention. Timing, global peak and frozen flag are supplied diagnostics; refer equation cards.|Worked values and metric limitations. Ask: why align a causal FIR for offline comparison? Misconception: alignment eliminates acquisition latency. Evidence: delay50samples remains stated.|
|40–80 (40)|0–6min load data/read units;6–10 run labelled contamination;10–20 run supplied FIR/median;20–28 inspect table/plots and stop checkpoint;28–35 compare3↔7;35–40 execute essential impulse assertions.|One measured investigation and a short verification reference. All methods evaluated on common interior; FIR is delay-aligned offline only.|Executed cells, error/retention table. Ask: which output is closest to original? Misconception: lowest output RMS means lowest error. Evidence: compare two different columns and reject that rule.|
|80–110 (30)|Students in pairs justify a processing decision using 10min table reading,10min local excursion and essential impulse evidence; frozen-flag detail supporting,10min operational limitations. Lecturer probes feature loss and references.|No threshold retuning. W13 principle of preserving physically useful features and freezing the reference/rule is transferred; this optional peak criterion differs from the W13 MAD screen; measured excursions are not fault labels. Compare lowest RMSE with transient retention.|A100-word recommendation naming method/settings or no smoothing, two metrics, limitation and additional measurement. Ask: would the controlled spike-removal claim generalise to field data? Evidence: students explain known added spikes versus unknown original content.|
|110–120 (10)|Students answer individual exit check; lecturer discusses a changed requirement then collects answers.|Synthesis: unfamiliar measured signal → justified processing → evaluation.|Exit: explain why median can lower clutter and still be unacceptable, and name one independent reference needed. Misconception: successful code proves a valid industrial decision. Evidence: rationale explicitly invokes physical objective.|
|Total|**120 minutes**|28-hour course endpoint|No extra compulsory lab.|

## Integration handoff
W9 owns FIR design; W10 owns IIR implementation/phase; W13 owns baseline threshold development. W14 reuses the existing FIR and a frozen threshold to evaluate preservation. Do not introduce Kalman/adaptive/wavelet denoising, a second investigation or parameter optimisation. Final course transfer: choose, apply and defend a workflow on unfamiliar measurements. Class timing remains a reasoned plan requiring a teaching pilot.

## Revised core/supplied delivery rule — J review
Core decision metrics are reference-relative RMSE and local useful-excursion retention. Timing, global peak, output RMS, score and frozen flag are supplied diagnostic columns/supporting discussion, not seven equal student targets. Keep the short useful-impulse-erasure verification essential. At practical minute 28 require the common-interior table/plot and a two-metric interpretation; stop extra exploration if missing. Compare median 3 versus 7 only, then write the 100-word decision memo. If delayed, defer detailed global-metric and threshold discussion within the same 120-minute class, preserving the physical decision and reference limitation.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
