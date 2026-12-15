# Week 1 — Introduction to Digital Signal Processing in Industrial Physics
Version 0.2; author B1. Baseline: AUTHOR_BRIEF v0.2; COURSE_MASTER v0.2 and remaining canonical documents v0.1, approved for development by user. Status: authored, specialist review pending.

## A. Overview and observable outcomes
DSP is the use of numerical operations on sampled measurements to answer a physical question. This week establishes the measurement-to-decision workflow; it does not survey algorithms. The primary investigation is **whether a supplied measured trace and its metadata support a defensible description of machine activity**. The exact signal source is reported by the shared loader; a microphone waveform is not relabelled vibration acceleration.

By the end students can:
1. Explain the roles of sensor, analogue conditioning, acquisition, numerical processing and interpretation in a measurement chain (CLO1).
2. Select a processing objective consistent with an industrial measurement question and available metadata (CLO2).
3. Interpret a time trace using units and duration, distinguishing a visible observation from a fault diagnosis (CLO4).

Prerequisites: introductory measurements, units, algebra, Python variables and arrays. Electives are not prerequisites. A brief in-class check asks what `x[0]` and a graph axis mean; scaffolded cells avoid requiring independent Python programming. Week 2 owns sampling adequacy, Week 3 owns quantisation, Week 4 owns quantitative amplitude descriptors. This week introduces sample rate only to construct time; no Nyquist theorem, FFT, RMS or filtering instruction.

## D. Exact 120-minute plan
All six blocks use the same investigation. Installation and local-data preparation are lecturer administration, not an additional lab.

| Time | Lecturer and student activities | Principle/math and expected output | Question, misconception and evidence |
|---|---|---|---|
| 0–15 (15) | Lecturer presents a machine-monitoring request: “Can this record establish that maintenance is necessary?” Students first write an observation and identify the measured quantity. | Physical quantity → transducer → analogue conditioning → acquisition → digital samples → interpretation. Output: one tentative question and one missing fact. | Ask “What did the sensor actually measure?” Misconception: a machine label establishes a fault. Evidence: student separates recorded amplitude from machine state. |
| 15–40 (25) | Lecturer explains analogue variation, digital arrays, metadata, calibration and useful variation versus unwanted interference. Pairs annotate a measurement chain and exchange metadata checklists. | A sample is a stored number with a measurement context. Output: chain labelled with quantity/units at each stage, and three necessary metadata items. | Ask “Does a voltage automatically mean acceleration?” Misconception: digital means exact. Evidence: student asks for sensitivity, range or calibration before unit conversion. |
| 40–60 (20) | Lecturer works the six-sample time-axis example; students calculate last-sample time and acquisition-bin duration. Brief optional affine calibration example is interpreted, not derived. | Essential: t[n]=n/fs; Ts=1/fs. Supporting: duration conventions and q=(v−v0)/S. Output: correct seconds and a calibration-condition statement. | Ask “Why is the last point not N/fs?” Misconception: 1000 samples are 1000 seconds. Evidence: correct endpoint and a unit check. |
| 60–95 (35) | Lecturer guides notebook launch, root discovery and data load (8 min); students inspect shape/metadata (7), plot full record and a zoom (10), alter view interval and annotate observations (10). | Time-axis construction and slicing only. Output: two labelled panels and an explicit provenance statement; numerical reference assertions pass. | Ask “Did zooming acquire new information?” Misconception: more detailed display increases sensor resolution. Evidence: same samples identified at matching times; interpretation response written before answer reveal. |
| 95–115 (20) | Pairs prepare a four-sentence technical handover. Lecturer challenges an unsupported diagnosis and requests operational context. Students select the next investigation objective, without implementing a later algorithm. | Observation → question → evidence needed → decision constraint. Output: a physically qualified recommendation with one alternative explanation. | Ask “What would distinguish operating change from damage?” Misconception: peaks or impacts uniquely identify damage. Evidence: students require speed/load/reference or calibration rather than asserting a cause. |
| 115–120 (5) | Individual exit check; lecturer samples answers, corrects sample-index/seconds confusion and previews Week 2. | Label axes; calculate t[3] at 1000 Hz; state one unavailable inference. Output: 3 short answers. | Evidence: 2/3 correct with physical qualification. Incorrect units trigger a targeted opening prompt next week, not a new homework lab. |

## Package index, A–J
A/D: this file. B/C: Industrial_Applications.md. E: Theory_and_Equations.md. F/G: both notebooks plus Lecturer_Notes.md. H: Assessment_and_Answers.md. I/J: Lecturer_Notes.md. Review_Report.md records author evidence and open gates.

Seven assessment items are a question bank; only the exit check and selected interpretation prompts fit inside class. A complete seven-question submission is optional unless institutional workload allocation approves it. Primary CLO3 is deliberately not claimed: students practise scaffolded execution, while assessment targets reasoning and interpretation.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
