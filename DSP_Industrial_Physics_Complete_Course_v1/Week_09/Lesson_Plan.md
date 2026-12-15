# Week09 — FIR digital filtering
Author B09; development version0.2. Read COURSE_MASTER v0.2 and CURRICULUM_MAP/CLO_ALIGNMENT/TOPIC_BOUNDARIES/REVIEW_LOG baseline v0.1, plus AUTHOR_BRIEF v0.2. Course mapping approved; lesson awaits independent review.

## A. Overview and measurable outcomes
One primary investigation: can a causal symmetric FIR meet an explicit low-frequency vibration measurement specification while retaining interpretable timing? The measured Paderborn record is an experimental healthy-bearing test-rig measurement in native amplitude, not a demonstrated fault or established denoising ground truth.
1. Explain finite impulse response, specified transition bands and constant delay for the chosen symmetric FIR (CLO1).
2. Select FIR length/cutoff against magnitude and timing requirements (CLO2).
3. Apply and verify a causal FIR in Python using measured data and controlled references (CLO3).
Primary CLO1/2/3; physical interpretation reinforces CLO4 without claiming all four primary outcomes.

Prerequisites: W2 sample rate/aliasing; W4 amplitude definitions; W5 convolution, causality and initial conditions; W6 spectra. W7 introduces density ratios in decibels; this week briefly defines amplitude-response dB as 20 log10 of dimensionless gain. W7–8 localisation supports the motivation but no transform is retaught. W10 compares IIR against the same specification; W14 later evaluates retained physical information instead of redesigning this FIR.

## Shared W09–W10 specification
At fs=64000Hz, preserve 0–2000Hz with magnitude within ±1dB of unity; suppress 5000Hz–Nyquist by at least40dB; transition 2000–5000Hz is unconstrained. Causal processing, timing target≤2ms algorithmic delay within useful passband, excluding DAQ/OS/buffering delays. These are **educational requirements**, not producer-approved bearing-diagnosis settings. W09 uses101 symmetric Hamming taps, firwin cutoff3500Hz; numerical response must be inspected, not inferred from the name. Cutoff is approximately half-amplitude/−6dB, not IIR Butterworth's critical half-power/−3dB definition.

## A–J package map
A,D: this file; B,C: Industrial_Applications.md; E: Theory_and_Equations.md; F,G: notebooks and Lecturer_Notes.md; H: Assessment_and_Answers.md; I,J: Lecturer_Notes.md; author evidence: Review_Report.md.

## D. Exact120-minute combined teaching and practical
| Minutes | Lecturer/student activity | Theory, physical example and maths | Output; question; misconception; evidence |
|---|---|---|---|
|0–15 (15)|Lecturer gives measurement specification; pairs identify useful and intentionally rejected bands.|Test-rig acceleration-channel native amplitude; no new equation.|Annotated pass/transition/stop bands. Ask what useful impact content may be rejected. Misconception high-frequency means noise. Evidence: one rejected-information risk.|
|15–40 (25)|Lecturer retrieves W5 convolution briefly then introduces filter specifications; students inspect a symmetric coefficient stem diagram in notes.|FIR response, M versus order, symmetric taps and causal implementation.|Label101taps/order100; ask why not instantaneous? Misconception FIR has no delay. Evidence: distinguish finite memory from zero delay.|
|40–60 (20)|Students calculate delay50samples, convert to0.78125ms; lecturer explains response gain/dB and cutoff convention.|Convolution, response magnitude and group delay; measured time axis uses nominal fs.|Worked delay and −6.02dB for gain0.5. Ask whether cutoff=passband edge. Evidence: students identify transition midpoint vs specification edge.|
|60–95 (35)|Run notebook:5min inspect data,10min design/response,10min causal reference and measured output,10min parameter exercise.|One Hamming FIR; actual freqz response and lfilter; controlled test verifies library behaviour.|Three figures maximum and printed pass/fail. Ask why first100 outputs have special support. Misconception same-length output means no boundary issue. Evidence: mark startup and truncated tail.|
|95–115 (20)|Pairs defend accept/reject under amplitude/timing requirements, noting discarded content. Lecturer compares conclusions across groups.|Specification compliance does not establish diagnostic suitability.|Three-sentence engineering recommendation. Ask which reference establishes that rejected band is unwanted? Evidence: no claim of fault removal or reconstructed truth.|
|115–120 (5)|Individual exit check: delay and one boundary limitation.|Retrieve equations only.|0.78125ms plus correct startup explanation; lecturer checks before dismissal.|

One primary algorithm; no filter-family catalogue, optimal design or IIR implementation. Optional101-to201-tap comparison uses the same Hamming method and remains inside the guided parameter activity. Timing feasibility is a design judgement, not a student field trial.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
