# Week 7 — Short-Time Fourier Transform and Spectrogram Analysis
Author B07, v0.2, 15 October 2026. Read canonical COURSE_MASTER v0.2; CURRICULUM_MAP, CLO_ALIGNMENT, TOPIC_BOUNDARIES, REVIEW_LOG planning baseline under AUTHOR_BRIEF v0.2. No topic change.

## A. Purpose and measurable outcomes
A whole-record spectrum cannot tell when acoustic events occurred. Students investigate one measured industrial-valve sound recording, comparing two fixed STFT window durations to choose a useful display of time-varying frequency content.
1. Select window duration, hop and frequency display range for a specified event timescale (CLO2).
2. Apply a supplied Python spectrogram workflow with a known sampling rate and explicitly defined colour units (CLO3).
3. Interpret time-localised spectral patterns while evaluating smearing, boundaries and the limits of fault inference (CLO4).

Prerequisites: W2 uniform sampling, Nyquist; W4 time-domain amplitudes; W6 FFT axis, PSD units, Hann-window leakage and bin-spacing limitations. Retrieval of these concepts is brief; FFT derivation, additional windows and new spectral estimators are excluded. W8 introduces a single CWT family's scale-dependent localisation, not re-teaching STFT. No assumption that electives were taken first.

## A–J index
A/D: Lesson_Plan; B/C: Industrial_Applications; E: Theory_and_Equations; F/G: notebooks and Lecturer_Notes; H: Assessment_and_Answers; I/J: Lecturer_Notes; self-execution and unresolved gates: Review_Report.

## D. 120-minute delivery
Primary question: when do acoustic bands or broadband bursts appear in this normal-labelled valve recording, and which fixed-window view best answers a specified timing question? A known chirp is a short software reference check, not a second industry investigation.

| Minutes | Lecturer: theory, equation and example | Student activity / expected output | Question, misconception and understanding evidence |
|---|---|---|---|
| 0–15 (15) Motivation | Show 10 s measured valve waveform; recall that W6 PSD averages over a record. State microphone units and mixed-background provenance. | Write a time-local question about an observed burst; distinguish observation from cause. | Ask “Could a whole-record peak tell when a valve actuated?” Error: frequency peak implies event time. Evidence: answer demands time-frequency representation and timing reference. |
| 15–40 (25) Principles | Slide one Hann window; each column summarises samples within that window. Explain L, H, overlap and centre time with one diagram. | Mark supports of two adjacent columns; describe fixed-window tradeoff in words. | Ask “Do 90% overlapping columns give independent 1 ms measurements?” Error: dense pixels equal independent resolution. Evidence: student draws overlapping supports. |
| 40–60 (20) Mathematical interpretation | Compute Tw=L/fs, Th=H/fs and df=fs/L for 256/2048 samples at16k. Interpret PSD and dB reference, no FFT derivation. | Complete parameter table and distinguish bin spacing from resolving ability. | Ask why longer L improves frequency localisation but smears a short event. Evidence: correct durations and mechanism; no claim zero padding changes physics. |
| 60–95 (35) Guided Python | 5 min metadata and loading; 5 min known-chirp test; 15 min two-window measured comparison; 5 min hop change; 5 min recording answers. | Run scaffold; inspect shared colour limits, annotate one time-frequency region, modify hop without changing L. | Ask what remains unchanged when H halves. Error: twice as many columns is twice as good time resolution. Evidence: correct window support despite denser display. |
| 95–115 (20) Interpretation | Set a 20 ms event-timing question; compare 16 and128 ms windows. Require distinction among event presence, physical mechanism and confirmed diagnosis. | Select shorter window for timing, qualify support width, give a limitation and request valve actuation log/background reference. | Ask whether a bright band proves leakage. Error: coloured pattern is diagnosis. Evidence: documented observation plus missing corroboration. |
| 115–120 (5) Exit | Query L=1024,H=256,fs=16000; explain W8 handoff. | Individual answer:64 ms window,16 ms hop,15.625 Hz bin spacing; window support limits localisation. | Evidence: at least one statement on overlap dependence and no fault inference. |

Total15+25+20+35+20+5=120 minutes, including code execution, questions and interpretation. Software/data setup occurs administratively before class; no additional programming lab is assumed. Optional applications remain background. Timing is a designed budget pending real-student pilot.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
