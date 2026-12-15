# Week 13 — Anomaly Detection and Signal Feature Extraction
Version 0.2; development against COURSE_MASTER v0.2 and approved Phase 1 boundaries. Primary CLO2, CLO3, CLO4.

## A. Purpose and outcomes
Turn measured vibration into transparent screening indicators; distinguish a deviation from a diagnosis.
1. Select RMS and crest factor and justify a recording-separated baseline/threshold/evaluation split (CLO2).
2. Apply windowed features and a guarded median/MAD score in Python (CLO3).
3. Evaluate held-out normal flags, damaged-labelled flags and operating-condition limitations (CLO4).
Prerequisites: W4 RMS/crest factor; arrays and masks; W12 operating context. Retrieve definitions briefly rather than reteach them. New content is baseline selection, threshold calibration and honest evaluation. W14 asks whether processing preserves these useful indicators; no denoising occurs here.

## A–J package index
A/D: this file. B/C: Industrial_Applications.md. E: Theory_and_Equations.md. F/G: notebooks and Lecturer_Notes.md. H: Assessment_and_Answers.md. I/J: Lecturer_Notes.md. Review evidence: Review_Report.md.

## D. Exactly 120 minutes, including all Python work
| Minutes | Lecturer activity / student activity | Theory, example and equation | Output and question | Misconception / evidence |
|---|---|---|---|---|
|0–15 (15)|Show measured rig provenance and split diagram; students identify missing field metadata|Vibration at N15_M07_F10; no new equation|Write what a flag permits; “What must be checked before maintenance?”|Flag means fault / student names calibration and operating state|
|15–40 (25)|Retrieve two descriptors, introduce baseline/calibration/test roles; pairs assign six recording cards|RMS and crest factor; independent file roles, dependent windows|Annotated split; “May healthy_3 choose threshold?”|Random window split is independent / student keeps all evaluation recordings untouched|
|40–60 (20)|Work median/MAD example and zero-scale case; students calculate score|m, d, S=max absolute feature deviations/d; strict S>q|Calculate S=4 versus q=3; explain units|MAD score is probability / student states dimensionless distance only|
|60–95 (35)|Guide 10 notebook cells: loading/inspection 5, features/reference tests 8, calibration 7, evaluation/plots 10, parameter sensitivity 5; students run and predict first|0.25 s nonoverlapping windows, 16000 samples; candidates 3,4,6|Two labelled plots and six-row table; “Which inputs selected q?”|Test-informed tuning / saved q is selected before test, alternative q is labelled exploratory|
|95–115 (20)|Facilitate one rig screening decision; groups compare q=6 and exploratory q=3, then recommend further measurement|Held-out labelled-normal fraction 0/16 or 4/16, dependent windows|Three-sentence evidence/limitation/action statement; “Can zero flags prove low deployment false alarms?”|16 windows means 16 independent machines / students reject transfer claim|
|115–120 (5)|Exit check and W14 handoff; students give a score limitation and preservation metric|No new algorithm|One parameter choice with reason; “Could smoothing erase crest evidence?”|Smooth is automatically better / students request transient retention check|

No hidden lab or required homework. Administrative installation uses the prepared course environment; if unavailable, lecturer runs notebook and students inspect supplied results during the same block. The 35-minute block assumes prepared data and runnable scaffold, not independent implementation. Real-student timing remains to be piloted.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
