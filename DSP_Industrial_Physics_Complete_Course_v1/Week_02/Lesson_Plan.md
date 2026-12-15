# Week 2 — Sampling, Sampling Frequency and Aliasing
Version 0.2 author draft; reads canonical COURSE_MASTER, CURRICULUM_MAP, CLO_ALIGNMENT, TOPIC_BOUNDARIES and REVIEW_LOG v0.1, COURSE_MASTER v0.2 under approved AUTHOR_BRIEF v0.2. Primary CLOs: 1, 2, 4. No additional CLO.

## A. Overview
Sampling chooses when a physical measurement is recorded. The same stored numbers may correspond to different continuous signals; a plausible-looking low-frequency trace is not proof of slow motion. Students use a deliberately controlled vibration-tone reference to expose this ambiguity, then inspect what reducing an authentic recording's sample rate does and does not establish.

By the end students will: (1) explain and calculate sampling interval, Nyquist frequency and sample count with units (CLO1); (2) select and justify sampling and analogue antialias requirements for a specified measurement bandwidth and interfering component (CLO2); (3) evaluate an apparent low frequency and explain the limits of post-acquisition recovery (CLO4).

Prerequisites: Week 1 sensor-to-array chain, labelled time plots, array indexing and Hz as cycles/second. Introductory algebra; no Fourier transforms. Start with a 0.01 s period → 100 Hz reminder. No elective is assumed completed. W3 changes amplitude resolution, not sample timing; W6 will quantify spectra, and W9–10 will design digital filters. We intentionally do not introduce those methods here.

## Package index (Sections A–J)
A and D: this file. B and C: Industrial_Applications.md. E: Theory_and_Equations.md. F and G: notebooks plus Lecturer_Notes.md. H: Assessment_and_Answers.md. I and J: Lecturer_Notes.md. Author execution, revision and remaining peer gates: Review_Report.md.

## D. Exact 120-minute class
One investigation: a measurement technician reports slow periodic vibration after reducing the recording rate. Does this establish a slow physical oscillation? Synthetic references are the ground-truth test; the measured transfer is the same acquisition decision applied to unfamiliar data, not a second case study.

| Time | Lecturer action and theory | Student action/output | Question, misconception and evidence |
|---|---|---|---|
| 0–15 (15) Motivation | Show 180 Hz cosine sampled at 200 Hz and a 20 Hz cosine; identify hypothetical acceleration unit m/s². Recall sensor → analogue conditioning → ADC → array. | Predict whether stored samples identify which vibration occurred; annotate where protection belongs. | Ask “Could both causes create these samples?” Misconception: a smooth drawn line is a measured trajectory. Evidence: students distinguish dots from interpolation. |
| 15–40 (25) Principles | Define sample clock, interval, Nyquist frequency, band limitation and alias ambiguity; sketch an analogue filter before ADC. State exact band limitation is idealised. | Label clock/units and sort three acquisition choices. Produce one sentence explaining irreversible ambiguity. | Ask “Does longer recording cure insufficient rate?” Misconception: more total points alone fix aliasing. Evidence: correct rate-versus-duration distinction. |
| 40–60 (20) Mathematics | Work fs=1000 Hz → Ts=1 ms; 180 Hz at fs=200 Hz → 20 Hz alias; show cosine sample equality. Explain strict fs>2B and unknown phase at equality. | Calculate 3 aliases and a 2-second record size; justify practical transition room rather than a universal oversampling multiplier. | Ask why a sine at exactly fs/2 can yield all zeros. Misconception: equality guarantees recovery. Evidence: written phase example. |
| 60–95 (35) Guided Python | 5 min loading/metadata; 8 min controlled prediction and plot; 7 min equality assertion; 10 min measured slice versus prefiltered reduction; 5 min parameter exercise. No filter-design theory. | Run notebook in order; predict alias before viewing; report actual helper provenance/units; change rate and explain changed dots. Record that filtering-before-reduction protects only the new rate. | Ask whether original ADC aliases could be repaired. Misconception: software can undo initial acquisition loss. Evidence: before/after stage diagram plus correct negative answer. |
| 95–115 (20) Industrial decision | Present 0–400 Hz vibration requirement, 1.8 kHz interference, options 800/1000/5000 Hz. Give transition constraints in assessment Q6. | Pair decision: choose defensible rate, analogue attenuation requirement and missing instrument evidence; interpret measured comparison cautiously. | Ask what a disappearance after prefiltering establishes. Misconception: it proves a machine fault. Evidence: report operation, not physical diagnosis. |
| 115–120 (5) Exit | Three prompts: 2 kHz → interval; 900 Hz at 1 kHz → alias; location of protection. Summarise handoff to amplitude digitisation. | Individual responses: 0.5 ms, 100 Hz magnitude, before original ADC (and before later rate reduction). | Require units and stage. Retrieve answers next week if confusion remains. |

Total: 15+25+20+35+20+5 = 120 minutes including coding and discussion. Installation/data preparation are logistical prerequisites, not extra conceptual homework. Optional background cases are not delivered in these blocks. Pilot timing remains unverified with real students.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
