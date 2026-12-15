# Week 3 — Digitisation, Quantisation and Measurement Resolution
Version 0.2; author B3. Approved contract v0.2 and canonical v0.1 boundaries read. Author draft; independent review pending.

## A. Overview and outcomes
A finite code represents a range of analogue amplitudes, not an exact physical value. Students choose range and bit depth while protecting against overload. One primary investigation: can a PV-monitor voltage channel represent a small voltage change without clipping? The voltage signal is a controlled teaching scenario; measured course vibration is a short transfer check, not PV data.

After the class students can:
1. Calculate ideal code width for a declared range and bit depth and explain the reconstruction convention (CLO1).
2. Select range/bit depth against both maximum input and a specified small-change requirement (CLO2).
3. Evaluate quantisation, clipping and independent accuracy limitations using numerical and plotted evidence (CLO4).

Prerequisites: W1 measurement chain, voltage units and arrays; W2 sample/time axis. No elective is compulsory. Give a 2-minute explanation of powers of two within principles. W2 owns time discretisation; this week owns amplitude discretisation. W4 next describes measured variation: do not equate quantisation residual with random physical noise.

## Package index (A–J)
A/D: this file. B/C: Industrial_Applications.md. E: Theory_and_Equations.md. F/G: Lecturer_Notes.md and notebooks. H: Assessment_and_Answers.md. I/J: Lecturer_Notes.md. Honest execution/review status: Review_Report.md.

## D. Exactly 120 minutes, combined teaching and Python
| Minutes | Lecturer activity / student activity | Theory, example, equation and Python | Expected output; diagnostic question; misconception; evidence |
|---|---|---|---|
| 0–15 (15) | Show PV monitoring requirement; pairs identify peak and small change. Clarify voltage-divider gain is supplied, not designed here. | Controlled 0–40 V channel with 20 mV change and 41 V excursion; no DSP method yet. | Annotated acquisition requirements. Ask: can more bits repair a clipped excursion? Misconception: yes. Evidence: student separately lists range and resolution. |
| 15–40 (25) | Draw four bins, then students assign four input samples to codes. Explain endpoint convention before coding. | L=2^b; step=(upper−lower)/L; midpoint reconstruction and saturation; sampling vs quantisation. | Correct codes including exact upper endpoint. Ask: why are there L bins but not both endpoint levels? Misconception: denominator L−1 always applies. Evidence: bins and reconstructed values match. |
| 40–60 (20) | Work 12-bit 0–40 V calculation; students compare 0–80 V and 14-bit options. | 9.765625 mV step; error bound; distinguish resolution, calibration and uncertainty. Deterministic half-step bound only; statistical model reserved for lecturer enrichment after W04. | Written range decision and error budget list. Ask: does 12 bits establish 9.77 mV absolute accuracy? Misconception: nominal bits guarantee accuracy. Evidence: students name independent calibration/noise limits. |
| 60–95 (35) | Demonstrate notebook cells 1–8 (20 min); pairs run parameter comparison and measured transfer (15 min). | Floor/bin operation, clip code, reconstructor; reference assertions; voltage/error plots, real measured trace retained in source units. | Saved plots and range/bit table. Ask: which points violate half-step bound and why? Misconception: all residuals are white noise. Evidence: overload mask explains large errors. |
| 95–115 (20) | Groups defend range choice using assessment Q4–Q6; lecturer probes limitations. | Distinguish observable small differences from guaranteed discrimination; no new algorithm. | 3-sentence recommendation with headroom, step and accuracy caveat. Ask what additional instrument information is needed? Evidence: justified constraint-based choice, no diagnosis claim. |
| 115–120 (5) | Individual exit: 8-bit ±1 V step; clipping versus accuracy. | Retrieval, not new material. | 7.8125 mV and an independent limitation; lecturer collects to plan W4. |

All installations and dataset preparation are lecturer administrative preparation. Optional background applications and extra reference questions are not compulsory extra class activities. Feasibility judgement is provisional until actual delivery; if students struggle, omit optional uniform-error model, not interpretation time.

## Revised core/supplied delivery rule — J review
Core: complete the PV range/step table and identify overload. Cap the measured requantisation transfer at 5 minutes inside the existing parameter/transfer allocation; it needs no second written case.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
