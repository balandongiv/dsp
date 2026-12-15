# COURSE_MASTER — delivery v1.0
## Purpose and student profile
An applied 14-week undergraduate DSP course for BSc Industrial Physics. Each week has exactly 120 minutes of combined teaching, guided Python, interpretation and formative assessment: 28 contact hours total. Students select a method for a physical measurement question, use readable library-based Python, and justify an interpretation with units, assumptions and limitations. Long derivations and sophisticated algorithm development are excluded.

Baseline preparation: introductory physics and measurements, algebra and basic calculus, introductory Python. Electives are neither universal prerequisites nor assumed to run in a fixed order. Brief just-in-time scaffolds cover arrays and plots (W1), sinusoidal frequency and time steps (W2), logs and physical calibration (W3–4), complex magnitude and phase (W6), and conditional use of probabilistic language (W13). Students need not know Fourier integrals, z-transforms, stochastic-process proofs or machine learning.

## Fixed CLOs
- CLO1: Explain fundamental digital signal processing concepts, principles and equations in relation to physical signals and measurement systems.
- CLO2: Select appropriate digital signal processing techniques and parameters for specified physical measurement problems and industrial applications.
- CLO3: Apply digital signal processing techniques using Python to analyse, visualise and process physical measurement signals.
- CLO4: Interpret and evaluate signal-processing results based on signal characteristics, physical principles and measurement limitations.

Only these four CLOs are authorised. Each week has two or three primary CLOs; incidental reinforcement does not justify claiming full coverage.

## Approved lead boundaries
Retain all 14 baseline topics and their order. Refine scope rather than add topics. W5 uses direct finite convolution and physical LTI limitations. W6 introduces spectra and one guided Welch estimate. W7 owns fixed-window time–frequency analysis. W8 uses a single continuous wavelet family; no DWT or wavelet denoising as core content. W9 FIR and W10 IIR use the same measurement specification to make tradeoffs visible. W11 owns cross-correlation delays; W12 uses provided autocorrelation as a lag diagnostic, with no new derivation. W12 owns time-index quality and operating trends. W13 owns simple baseline-based feature thresholds, not a machine-learning survey. W14 compares already learned linear filtering with a median filter and evaluates physical-information retention; no adaptive, Kalman or wavelet-denoising survey.

## Shared teaching contract
One primary investigation per week, with at most one primary method and one purposeful comparison. Supplementary applications remain lecturer reference material. Default time allocation: motivation 15 + principles 25 + mathematical interpretation 20 + guided Python 35 + industrial interpretation 20 + exit check 5 = 120 minutes. These blocks include student execution and questions; they are not 120 minutes of lecture plus a lab. Adjustments must retain 120 and be reviewed by J.

Pre-class installation and downloads may be supported administratively; do not hide mandatory conceptual teaching or a second lab in assumed preparation. Prepared local data and an executable environment are required so internet or package installation does not consume the class. Baseline student programming support belongs inside the 35-minute guided activity.

## Common notation and scientific limits
t is seconds; n and lag k are integer sample indices; fs is samples/s (Hz), Ts=1/fs seconds; x[n] is a measurement in its stated unit U: a calibrated physical unit where supported, or explicitly uncalibrated native/digital amplitude where calibration is unavailable; N is sample count. Frequency f is Hz; angular digital frequency omega is rad/sample when needed. Distinguish amplitude spectrum U from PSD U²/Hz and from dimensionless relative values. State whether amplitude is peak or RMS and whether DC is removed. A logarithm acts on a dimensionless ratio. A dataset in g must explicitly specify the conversion convention before reporting m/s².

An observed peak, lag or anomaly flag is not a confirmed cause or fault. Require operating state, calibration, measurement chain, reference information and uncertainty before making diagnostic claims. Simulated signals are labelled controlled educational references, never authentic measurements. Changes deliberately injected into measured data are identified separately from original measurements.

## Agent organisation and version discipline
A is the lead coordinator. Phase 1 uses C (integration), D (physics), E (dataset feasibility), G (mathematics), I (alignment), with supporting H/J/F/K checks scoped to planning. These checks do not substitute for their full later reviews. B1–B14 were assigned and delivered all14weekly packages after approval; author roles1–5 also served6–10 in successive batches, followed by distinct authors11–14. Runtime concurrency is limited: retain individual authorship and reviewer roles while scheduling development/reviews in batches; do not imply all 25 roles run simultaneously.

All workers must read the canonical five shared documents at their approved version before writing. Each submission records version read, dependencies, proposed changes and evidence. C recommends cross-week changes; A records the rationale and propagates version updates. Material topic changes return to course-wide review. User approved progression beyond Phase 1 on 15 October 2026 at 06:44 Malaysia time. Mapping v0.1 is approved as the development baseline; this coordination version is v0.2. Final release still requires all gates.

## Subsequent release gates
Develop A–J weekly sections and the eight requested files plus needed support files; source metadata and frozen teaching subsets; lecturer and student notebooks. Every week receives D, G, F, C, J, I and H review, with K checking sources/editorial reproducibility. Findings use critical/major/minor/acceptable categories, owners, action and recheck evidence. Require two substantive passes; count a revision only when a finding is changed and rechecked. Keep disagreements and unresolved issues visible.

F executes every notebook independently in a clean environment, records versions, timings and meaningful reference-signal assertions. No static reading earns an execution pass. Dataset access, licence, units and rate are individually evidenced. A successful website lookup is not a download verification. Pin a tested environment after development, not now.

Quality weights: technical/mathematical 20; industrial relevance 20; clarity/accessibility 15; Python and verified data 15; CLO/assessment 10; cross-week consistency 10; 120-minute feasibility 10. Threshold 85/100 AND all mandatory gates: no critical scientific error, serious execution failure, unsupported dataset verification, major duplication, time violation or significant prerequisite gap. Final lesson-quality judgements appear in Final_Quality_Audit/Quality_Scorecard.md; scores never waive deployment/review gates.

## Delivery record
All14weeks contain the requested eightfiles,A–Jcontent and lecturer/student notebooks. C,D,F,G,H,I,J,K reviews and actual rechecks are recorded in Final_Quality_Audit. Consult Curriculum_Audit.md and Outstanding_Issues.md for the final release boundary. Fresh-process cell execution is distinguished from socket-blocked Jupyter transport. Prepared subsets/data licences and explicit uncalibrated-native conventions supersede Phase1 candidate assumptions.
