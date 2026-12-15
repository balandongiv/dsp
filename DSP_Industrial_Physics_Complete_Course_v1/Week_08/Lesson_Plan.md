# Week 8 — Wavelet Transform and Transient Signal Analysis
Version 0.2, author role B08 (distinct from earlier B03 assignment). Canonical five documents and AUTHOR_BRIEF v0.2 read; mapping v0.1 boundaries approved by master v0.2. Draft pending independent review.

## A. Topic and measurable outcomes
A multiscale representation can locate brief oscillatory activity while retaining slower components. CWT changes the effective analysis duration with scale; it does not make arbitrary time/frequency precision possible. Primary investigation: where does local vibration activity occur in a measured healthy-bearing trace, and what does the representation permit us to conclude?

Students will:
1. Select a frequency/scale range and valid interior interval for a one-family CWT investigation (CLO2).
2. Apply a supplied PyWavelets workflow and compare it with a precomputed fixed-window STFT (CLO3).
3. Interpret a scalogram without equating coefficient magnitude, PSD, physical event labels or fault diagnosis (CLO4).

Prerequisites: W2 sampling/rate, W4 trace features, W6 frequency/spectral limitations, W7 fixed-window spectrogram reading. Reuse the established W7 method through a prepared STFT of the same Paderborn excerpt used by this CWT; this is a new fixture, not the MIMII spectrogram output from W7. Do not derive STFT again. W9 next introduces processing/filter design: CWT here is analysis only, not filtering or denoising. No DWT, reconstruction, wavelet-family survey or proof of admissibility.

A–J index: A/D here; B/C Industrial_Applications.md; E Theory_and_Equations.md; F/G Lecturer_Notes.md and notebooks; H Assessment_and_Answers.md; I/J Lecturer_Notes.md. Review_Report contains executed evidence, not claimed peer approval.

## D. Exactly 120 minutes including Python
| Minutes | Lecturer and student actions | Theory, maths and signal | Output / question / misconception / evidence |
|---|---|---|---|
| 0–10 (10) | Show measured excerpt and ask pairs to distinguish a visible short burst from a labelled impact. | Primary bearing-vibration question, native amplitude; no causal assumption. | Annotated candidate time; ask what labels are absent? Misconception: burst proves defect. Evidence: separate observation from cause. |
| 10–35 (25) | Stretch one Morlet wavelet diagram; students match large/small scale with low/high frequency. Recall W7 in two minutes. | CWT coefficients, variable effective duration, relative magnitude and edge contamination. | Match four scale/frequency pairs; ask why long wavelets blur onset? Misconception: CWT beats all tradeoffs. Evidence: correct localisation tradeoff in words. |
| 35–50 (15) | Work fs=2000 Hz scale 20→100 Hz; students calculate conservative edge margins. | Scale-frequency mapping, pseudo-frequency, sample period; essential conversion, supporting transform expression. | Units-labelled calculations; ask why sampling_period=1 is wrong here? Misconception: scales are Hz. Evidence: explain 20 dimensionless versus 100 Hz. |
| 50–90 (40) | 15 min guided controlled check, 15 min measured plot, 10 min paired parameter task. | One cmor1.5-1.0 CWT; load supplied STFT, identical measured window. Assertions for tone location and injected burst timing. | Two figure groups; ask whether colour values across methods are comparable? Misconception: both colourbars PSD. Evidence: student names distinct normalisation and valid interior. |
| 90–115 (25) | Groups answer Q4–Q6 using real scalogram and printed parameters; lecturer probes evidence. | Physical interpretation and method choice; no new algorithm. | Short justified recommendation; ask what reference information would confirm an impact/fault? Evidence: uses metadata, rejects unsupported causal label. |
| 115–120 (5) | Individual exit: larger scale means what? Which observations near boundaries are unsafe? | Retrieval and next-week bridge. | Lower pseudo-frequency, longer support; flag edge-sensitive region. Collect misconceptions before W9. |

Optional background cases and full question bank are not additional required classroom activity. The 40-minute Python includes explanations, execution and student questions; actual student feasibility remains to be piloted.

## Revised core/supplied delivery rule — J review
Core: run the supplied transforms, convert one scale/frequency setting and annotate one interior region plus an edge limitation. There are two figure groups (reference, then the same-excerpt comparison), not three separate investigations. At practical minute 20 require provenance plus a valid same-window comparison before narrowing the frequency range. Transform internals/reference assertions are supplied checks; the minimum product is one annotated comparison and a method/edge caveat.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
