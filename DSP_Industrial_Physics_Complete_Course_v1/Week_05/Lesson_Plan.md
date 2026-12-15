# Week 5 — Discrete-time systems, impulse response and convolution
Version 0.2 author draft; B05. Baseline: canonical COURSE_MASTER v0.2; CURRICULUM_MAP, CLO_ALIGNMENT, TOPIC_BOUNDARIES, REVIEW_LOG v0.1; approval/development contract AUTHOR_BRIEF v0.2. No change of topic or order proposed.

## A. Overview and observable outcomes
A measurement is not only a list of values: a sensor or processing stage spreads an input event through time. This lesson predicts that spreading using one simple, causal averaging system, then asks what information was lost.

By the end students can:
1. Explain impulse response and the linear, time-invariant assumptions behind finite convolution (CLO1).
2. Apply finite convolution in Python and verify output length, sample timing and boundaries (CLO3).
3. Interpret smoothing and delay, and identify why saturation or a changing gain violates the stated model (CLO4).

Prerequisites: W1 sampled arrays and units; W2 sample interval; W3 clipping; W4 amplitude and RMS. No calculus derivation or Fourier knowledge required. A two-minute retrieval prompt checks x[0], seconds per sample and clipping. W9 later turns this finite-response idea into specifications and FIR design; W10 introduces recursive responses. This week does not design a filter, estimate frequency response, revisit rolling RMS or introduce a z-transform.

## Package index, A–J
A and D: this file. B–C: Industrial_Applications.md. E: Theory_and_Equations.md. F: both notebooks plus Lecturer_Notes.md. G: dataset section of Lecturer_Notes.md and central catalogue. H: Assessment_and_Answers.md. I–J: Lecturer_Notes.md. Review evidence: Review_Report.md.

## D. Exactly 120 minutes, including student code execution
One investigation: can an averaging measurement stage preserve the amplitude and timing of a short event? The controlled pulse establishes the answer; an authentic trace supplies a transfer case, not a second investigation. Background applications are optional lecturer context.

| Minutes | Lecturer activity and theory / equation | Student activity and expected output | Prompt, misconception and evidence |
|---|---|---|---|
| 0–15 (15) | Show a brief pulse and a smoothed trace. Explain an acquisition/processing stage as input→system→output. Retrieve t=n/fs and measurement units. | In pairs label axes and predict whether the processed peak occurs at the same time and has the same amplitude. Write one measurement question before running code. | “Would a smoother reading support an impact-amplitude decision?” Misconception: smooth means correct. Evidence: students distinguish readability from peak preservation. |
| 15–40 (25) | Define discrete impulse, response, linearity, time invariance, causal system, zero initial state. Use a three-tap average as the sole model. Demonstrate shifted impulses with cards/array entries. | Sketch output for one unit sample, then for twice that sample two indices later; reject a clipping example as nonlinear. | “What must remain the same when we shift the input?” Misconception: h is the measured input. Evidence: shifted/scaled response sketch is correct. |
| 40–60 (20) | Work y[n]=sum h[k]x[n−k] with x=[0,3,0,0] V and h=[1/3,1/3,1/3]. State zero extension, N+M−1 and valid region. Derive timing by sample positions, not transform algebra. | Calculate full output [0,1,1,1,0,0] V. Label first full-history sample n=2 and report response centroid shift 1 sample. | “Which first outputs depend on samples we never measured?” Misconception: full convolution adds measured samples. Evidence: edge annotations separate assumed from measured history. |
| 60–95 (35) | Guide notebook: 5 min loading/metadata, 10 min pulse/reference assertions, 10 min measured trace plus valid interval, 10 min change M=3 to 9 and interpret. Explain array slicing and plotting within this time. | Run all cells in order; verify assertions; plot with units; record one value for peak attenuation and delay of controlled pulse; predict and run new M. | “Why plot valid outputs at t[M−1:]?” Misconception: same mode automatically means causal alignment. Evidence: student explains endpoint timestamps and highlights boundary loss. |
| 95–115 (20) | Facilitate decision for impact measurement versus a slow-level display, using the same investigation and supplied result table. Separate an intentionally applied processing model from identification of the original sensor. | Write a four-sentence recommendation: observation, model assumption, technical tradeoff, extra measurement needed. Complete one interpretation and one transfer question. | “Can this output establish that the machine impact is weaker?” Misconception: modelled output proves physical change. Evidence: recommendation preserves raw data and requests calibration/operating context. |
| 115–120 (5) | Exit check: impulse response meaning, causal boundary, saturation counterexample. Collect responses; summarise handoff to W6. | Answer three short prompts, without code, and identify remaining confusion. | Evidence: response names both a model assumption and an information-loss risk. |
| **Total** | **120 minutes** | | |

Optional backgrounds, installation and lengthy report-writing are not extra compulsory lab work. Environment and local subset are prepared before class; any failed setup uses lecturer projected output within the same 35-minute block. Feasibility is a reasoned planning judgement pending a student pilot.

## Revised core/supplied delivery rule — J review
The centroid computation is supplied validation code. Students interpret one response delay and one boundary effect; they do not derive or reproduce weighted-centroid code.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
