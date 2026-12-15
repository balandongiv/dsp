# Week 11 — Correlation and time-delay analysis
Development v0.2; approved contract and canonical five read on 15 October 2026. Author B11. Primary CLOs 2, 3, 4 only.

## A. Overview and measurable outcomes
Estimate relative timing between related sampled records, then decide whether that estimate addresses a physical question. By the end students can:
1. Select mean removal, a plausible lag bound and a similarity convention for a specified synchronisation problem (CLO2).
2. Apply cross-correlation and correctly convert its signed peak lag to delay in seconds using a checked argument order (CLO3).
3. Evaluate ambiguity caused by periodicity, shared interference, clock offset, unknown geometry and waveform changes (CLO4).
Prerequisites: W2 sampling/time axes; W4 mean and signal variability; W5 finite-record boundaries; W9–10 filter delay as a possible confound. No probability proof or FFT re-teaching. W12 may retrieve correlation for a supplied autocorrelation diagnostic; this week does not teach trend modelling or forecasting.

## Package index
A and D: this file. B and C: Industrial_Applications.md. E: Theory_and_Equations.md. F and G: both notebooks and Lecturer_Notes.md. H: Assessment_and_Answers.md. I and J: Lecturer_Notes.md. Review_Report.md records status honestly.

## D. Exactly 120 minutes, including Python
| Time/min | Lecturer / student actions | Theory, example and equation | Output, question, misconception and evidence |
|---|---|---|---|
|0–15 (15)|Introduce two recorders observing one valve; students list timing and calibration metadata needed.|Primary investigation: controlled delayed copy of measured MIMII audio, not two independent physical arrivals.|Output: delay-vs-propagation question. Ask what is known about clocks. Misconception: lag proves travel time. Evidence: students request synchronisation information.|
|15–40 (25)|Slide two short unequal pulse arrays on board; pairs predict which shift aligns them. Introduce globally demeaned records and overlap.|Cross-correlation sum, finite overlap, declared correlate(x,y) order; same acoustic excerpt and delayed copy.|Output: sketch with negative peak lag for delayed y. Ask why edge overlaps are risky. Misconception: positive delay requires positive library lag. Evidence: correct leader stated in words.|
|40–60 (20)|Work −64 samples at 16 kHz; introduce normalised overlap-energy score and ±10 ms search. Students check units and limits.|Delay = −k/fs; score denominator; no derivation. Explain 62.5 μs grid is not a confidence interval.|Output: 4 ms delay, x leads. Ask what changing fs without resampling does. Misconception: score near one establishes causation. Evidence: correct assumptions and counterexample.|
|60–95 (35)|Guide notebook loading (5), controlled sign reference (7), measured-copy construction (6), estimate and plot (10), parameter exercise (7). Students predict before each run.|One correlation workflow; gain and added offset; bounded search, peak neighbourhood and zero-lag comparison.|Output: two labelled figures and delay statement. Ask what happens when bound excludes injected shift. Misconception: best allowed lag is always true lag. Evidence: students flag boundary maxima as unreliable.|
|95–115 (20)|Groups answer actual-stimulus Q4–Q6; lecturer distinguishes plausible scenario from measured result.|Periodic 100 Hz ambiguity and clock-offset scenario; do not add another computational method.|Output: decision memo with required independent measurements. Ask whether geometry is available. Misconception: correlation identifies valve fault. Evidence: recommendation for timing calibration rather than fault claim.|
|115–120 (5)|Individual exit Q1 and Q7 prediction; lecturer checks sign and one limitation.|Retrieve convention and sampling interval.|Output: signed milliseconds and one defensible caveat. Evidence: answer includes which channel leads.|

Only Q1/Q7 exit fragments and Q4–Q6 group discussion occur in class; remaining questions form a lecturer assessment bank, not extra compulsory contact time. Setup is prepared offline; installation is administrative, not hidden conceptual prework. Contact-time feasibility is a design judgement pending classroom pilot.

## Revised core/supplied delivery rule — J review
The custom overlap-normalisation loop is supplied instrument code, not a programming exercise. Students run the known-delay test and interpret sign, search-bound failure and limitations; they need not reproduce or trace the loop.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
