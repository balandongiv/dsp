# Week 12 — Time Series Analysis of Industrial Signals
Version 0.2; author B12; approved curriculum v0.2 and v0.1 boundaries read. Development draft awaiting independent specialist review.

## A. Overview, outcomes and prerequisites
A physical measurement is not just a column of values. Its timestamps determine which comparisons, windows and lags are meaningful. The primary measured investigation is domestic electricity monitoring used as a transparent transfer case for industrial energy monitoring: inspect seven days, preserve gaps, choose a trailing summary, and qualify persistence. The data are not solar/PV or industrial-plant measurements.

1. Select a timestamp-quality, missing-data and fixed-duration aggregation policy for a specified monitoring question (CLO2).
2. Apply a trailing pandas summary and supplied contiguous-segment autocorrelation diagnostic to timestamped measurements (CLO3).
3. Interpret slow evolution and persistence while identifying operating-state, missingness and future-information limitations (CLO4).

Prerequisites: W4 mean and local summaries; W5 averaging and boundaries; W11 correlation interpretation; introductory Python arrays and plots. The lecturer recalls these concepts for five minutes inside principles, without reteaching equations or cross-sensor delay. W13 transfers support/reference-separation discipline to different short bearing recordings; this week does not define anomaly thresholds or forecasting models.

## A–J file index
A/D: this plan; B/C: Industrial_Applications.md; E: Theory_and_Equations.md; F: both notebooks and Lecturer_Notes.md; G: Lecturer_Notes.md dataset record; H: Assessment_and_Answers.md; I/J: Lecturer_Notes.md; review evidence: Review_Report.md.

## D. Exactly 120 minutes including student execution
| Time/min | Lecturer action and theory/example | Student action/output | Question, misconception and evidence |
|---|---|---|---|
| 0–15 (15) | Frame an energy-monitoring decision: identify periods of sustained demand. Show UCI provenance, kW minute averages, and naive timestamps; distinguish a missing value from absent timestamp. | Pairs annotate measurement quantity, interval, missing metadata and a forbidden inference. | Can this show 50 Hz harmonics? Misconception: minute average is an instantaneous waveform. Evidence: explains why waveform detail was not retained. |
| 15–40 (25) | 5-minute W4/W11 retrieval, then timestamp order/duplicates, regular grid, NaN versus zero, gaps before processing, and why 60 rows need not mean 60 minutes. Show a supplied four-timestamp example. | Locate the absent timestamp and refuse zero fill without evidence; choose regular-grid alignment and a declared coverage rule. | Does reindex create new measurements? Evidence: labels inserted points missing and states one justified gap policy. |
| 40–60 (20) | Interpret trailing window (t−W,t], minimum coverage, simple slope as description; contrast centered window using a hand-worked future value. Explain supplied lag diagnostic on one complete segment; no correlation derivation. | Calculate a three-minute mean, identify future leakage and interpret the supplied lag10min; slope arithmetic is supporting only. | Is persistence proof of a daily cycle? Evidence: distinguishes dependence from periodicity and trend. |
| 60–95 (35) | Guide notebook: setup/load 5; timestamp/coverage audit 8; trailing summary and plots 10; inspect supplied ACF 5; parameter exercise and interpretation 7. Assist execution inside time. | Run scaffold; record two real missing values; generate labelled raw/summary plots; change 60 to 30 minutes; discuss one tradeoff. | Why do summaries disappear near gaps? Evidence: connects missing output to complete-window policy, not low power. |
| 95–115 (20) | Use assessment Q4/Q5 stimuli and one industrial transfer scenario. Discuss demand context, descriptive slope and operating states. | Pairs choose a trailing method and request equipment schedule, calibration/timezone and commissioning baseline before escalation. | Can one week establish long-term drift? Evidence: conditional conclusion with stated measurement support. |
| 115–120 (5) | Exit check: timestamp gap, causal window, one inference limit. | Three written decisions, one sentence each. | Correct independently; unresolved misconception recorded for next class. |

Total 15+25+20+35+20+5 = 120. Installations and data preparation are lecturer administration, not hidden student teaching time. With environment failure, use the supplied numerical stimuli and printed notebook figures within the same time; rerun programming later only as an optional support opportunity. Readiness is a teaching-pilot judgement until observed in class.

## Revised core/supplied delivery rule — J review
Core: inspect timestamp/gap support, choose a complete-window coverage policy, compare 30/60-minute trailing summaries and justify the labelled plot. ACF remains a supplied five-minute interpretation only. Endpoint-slope calculation and alternating-reference ACF arithmetic are supporting run-only checks, with no mandatory hand calculation. At practical minute 20 require one actual timestamp with a missing measurement; separately report whether grid timestamps are absent, a coverage rule and a summary plot before any stretch discussion. Minimum output: that finding, one labelled plot and a window justification. Protect the final seven practical minutes for prediction/parameter interpretation; do not teach another algorithm.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
