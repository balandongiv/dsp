# Week 04 — Time-domain signal analysis and noise characterisation
Version 0.3; author B4; approved boundary read: COURSE_MASTER, CURRICULUM_MAP, CLO_ALIGNMENT, TOPIC_BOUNDARIES, REVIEW_LOG v0.1 plus AUTHOR_BRIEF v0.2; COURSE_MASTER approval updated to v0.2 by lead. User approval is recorded by the lead in the author contract.

## A. Overview and outcomes
Students describe one finite measured record without mistaking variability for unwanted noise. The primary classroom investigation is: **Which intervals contain larger recorded fluctuations, and what additional evidence is needed to call them noise?** The measured channel is Paderborn K001 healthy test-rig vibration, sampled at nominal 64 kHz; retain its native amplitude units because calibration is unverified.

After the lesson students can:
1. Explain and calculate mean, RMS and record standard deviation, separating offset from variation (CLO1).
2. Apply Python to compute amplitude descriptors and a valid-window local RMS trace (CLO3).
3. Interpret interval differences with units and measurement limitations without diagnosing a fault or declaring all fluctuations noise (CLO4).

Prerequisites: W1 measurement chain, array slicing and labelled plots; W2 sample rate and seconds; W3 amplitude resolution and clipping. No FFT, probability proof or advanced Python required. W5 next asks how a processing system changes a trace; W12 later introduces timestamps/trends and W13 threshold-based screening. Local RMS here is descriptive, not a monitoring model.

## Package index A–J
A,D: this file. B,C: Industrial_Applications.md. E: Theory_and_Equations.md. F,G: both notebooks and Lecturer_Notes.md. H: Assessment_and_Answers.md. I,J: Lecturer_Notes.md. Review evidence: Review_Report.md.

## D. Exactly 120 minutes including Python
| Minutes | Lecturer and student activity | Theory / example / equation | Expected output; question; misconception; evidence |
|---|---|---|---|
| 0–15 (15) | Lecturer shows the measured trace and metadata; pairs mark an interval they would inspect. | Measurement variation may reflect source, operating state, interference or acquisition. No new equation. | One observation and one missing metadata item. Ask: what makes a fluctuation unwanted? Misconception: jagged means defective. Evidence: student identifies an intended signal component. |
| 15–40 (25) | Lecturer defines mean, raw RMS, centred RMS, peak and crest factor using [2,4] V; students predict the effect of +3 V. | Mean, record SD, RMS and DC contribution; same units as signal except crest factor. | Completed descriptor table. Ask: which measure changes under offset? Misconception: SD always equals RMS. Evidence: students distinguish raw from centred RMS. |
| 40–60 (20) | Students calculate [2,4] V by hand, check mean-square identity, then mark valid local-window supports. Lecturer explains N versus N−1. | RMS²=mean²+SD_0²; trailing complete-window RMS. | 3 V, sqrt(10) V, 1 V and sample SD sqrt(2) V; first available window end. Ask: may we replace N by N−1 in the identity? Evidence: no, with reason. |
| 60–95 (35) | Students run the provided notebook in order (5 min load/inspect, 10 min descriptors, 10 min local RMS, 10 min parameter task). Lecturer circulates and checks units/shape. | One measured investigation; short controlled references verify implementation. | Three concise labelled figure groups and three interval summaries; change window from 20 to 100 ms where record permits. Ask: why does the first result occur late? Misconception: missing edge values are zero vibration. Evidence: students report valid support and explain smoothing of brief changes. |
| 95–115 (20) | Groups answer the industrial transfer scenario and compare fixed physical intervals using the same settings. | Noise designation requires objective/reference; peak and crest factor depend on bandwidth, duration and clipping. | Three-sentence finding with units, limitation and next measurement. Ask: is larger RMS a fault? Evidence: distinguishes observation, explanation and confirmed diagnosis. |
| 115–120 (5) | Individual exit check then lecturer closes. | Retrieve offset identity and one interpretation limit. | Explain why [2,4] has RMS > SD; specify one needed reference. Check answers before departure. |

## Scope and teaching alternatives
Mean removal is an explicit analytical transformation, not proof that the mean was sensor error. Core has one investigation and three concise figure groups (raw trace, baseline local RMS, two-window overlay). Supplementary applications and sample-SD inference are lecturer context, not extra required labs. Optional repeat measurements can deepen uncertainty awareness but require more contact time and remain outside this lesson. Standard descriptive statistics are accessible and transferable; they cannot identify frequency content, distinguish overlapping sources or establish causation. Avoid expanding into spectral noise colours or trend fitting.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
