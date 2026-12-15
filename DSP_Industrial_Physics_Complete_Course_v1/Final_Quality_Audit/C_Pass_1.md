# C — Curriculum integration, independent Pass 1

Review baseline: REVIEW_PROTOCOL development v0.2; COURSE_MASTER v0.2; CURRICULUM_MAP, CLO_ALIGNMENT, TOPIC_BOUNDARIES and REVIEW_LOG canonical planning documents. Reviewed actual weekly artefacts, not author self-check alone. Initial batch: Weeks 01–05, 15 October 2026. Week 04 Lesson_Plan was v0.3; other lesson plans v0.2 at inspection. No weekly file edited by C.

## Evidence and limits

For each of Weeks 01–05, read all eight required files: Lesson_Plan.md, Lecturer_Notes.md, Theory_and_Equations.md, Industrial_Applications.md, Assessment_and_Answers.md, Review_Report.md, and every source cell in both Student_Notebook.ipynb and Lecturer_Notebook.ipynb. Notebook cell references below are zero-based. This is independent curriculum/source inspection; C does not certify code execution, data acquisition or student timing. Prepared source and native-amplitude qualifications were read as supplied, without replacing them with assumed calibration. Fresh-process code evidence and blocked Jupyter TCP/IPC transport remain F's distinct execution judgement. Role reuse due to runtime concurrency is an administration constraint, not proof of independent reviews.

No critical or major integration defect identified in this batch. Minor corrections below should be closed in the substantive revision/recheck cycle. Absence of a major finding is supported by the actual distinctions checked in the acceptable-evidence table; it is not final release approval.

## Findings requiring action

| ID | Week / exact file and section | Severity | Specific finding and reason | Action / owner | Pass 2 status |
|---|---|---|---|---|---|
| C1-01 | W02 Lecturer_Notes.md, `F. Demonstration delivery`, first paragraph | Minor | Installation lists unpinned packages instead of the central requirements used by W01/W03/W04/W05. This creates a divergent environment workflow despite common library conventions. | B2: replace command with installation from `Code_Validation/requirements.txt` at package root; list week-specific dependencies for information only. | Pending actual revision inspection |
| C1-02 | W02 Industrial_Applications.md, paragraph after application table; W03 Theory_and_Equations.md, `Essential measurement reasoning`; W04 Lecturer_Notes.md, `Troubleshooting` | Minor | Historical conditional source descriptions remain: “If the shared source is acoustic,” “recorded audio trace,” and “Relative audio amplitude.” The frozen measured activity is Paderborn vibration throughout the notebooks. General acoustic transfers are useful, but these phrases blur the selected case versus optional analogy and invite copying the wrong unit context. | B2/B3/B4: name selected measured vibration in core workflow. Retain audio only as explicitly optional transfer example, without implying the loader may silently switch sources. | Pending actual revision inspection |
| C1-03 | W03 Theory_and_Equations.md, `Supporting: uncertainty interpretation, not compulsory derivation`; Lesson_Plan.md, 40–60 min | Minor | The standard-deviation quantisation-error model precedes W04's introduction of SD. The approximation is correctly qualified, but the prerequisite is not introduced at W03 level and the mathematics could grow into duplicate statistics teaching. | B3: label this lecturer enrichment/post-W04 retrieval, excluded from core assessed/timed W03, or add a one-sentence intuitive spread definition with no calculation requirement. Preserve deterministic half-step bound as W03 core. | Pending actual revision inspection |
| C1-04 | W04 Student_Notebook.ipynb and Lecturer_Notebook.ipynb cell 8 (`Parameter activity`), cell 9; Lesson_Plan.md 60–95 min | Minor | The second window's maxima and length are printed but its trace is not plotted. Students are asked how brief changes differ after changing 20 to 100 ms; a maximum alone does not show temporal spreading. This weakens the handoff from descriptive window support to W12's later time-series window choices. | B4: overlay second-window output at its own endpoint times on the existing local-RMS panel, or narrow the activity explicitly to support/length and numeric maxima. Do not add trend modelling or an extra investigation. | Pending actual revision inspection |
| C1-05 | W05 Theory_and_Equations.md, `Supporting — response centroid`; Lesson_Plan.md 40–60 min and notebook cell 9 | Minor | Centroid is a defensible new geometric support concept, but its introduction could be mistaken for early W09 group-delay theory. The existing exclusion is good; handoff can be more precise. | B5: explicitly say weighted centre of coefficient positions is the only required W05 interpretation; W09 owns frequency-dependent phase/group-delay interpretation. Keep isolated-positive-pulse centroid test and peak-index warning. | Pending actual revision inspection |

These actions are bounded refinements, not permission to change topics or add compulsory content. Critical/major source, mathematics or code findings from other roles may still change release status.

## Per-week substantive acceptable evidence

| Week | Actual files/cells inspected for integration | Productive progression / boundary checked | Integration result |
|---|---|---|---|
| 01 | Lesson_Plan A/D; Theory essential time axis and supporting calibration; both notebook cells 4–12; assessment 4–7 | Introduces measurement chain and indexed time, not sampling adequacy. Zoom preserves samples and teaches description versus diagnosis. W02 can retrieve time arithmetic while adding acquisition-bandwidth decisions. No FFT, RMS or filtering in source. | Acceptable subject to general review gates. No change required by C for W01. |
| 02 | Theory sampling condition/alias and supplied rate reduction; notebook cells 3–10; assessment Q4/Q6/Q7 | Time-grid reuse is productive because it now determines tone ambiguity and acquisition specification. resample_poly is explicitly a supplied prefilter operation, not FIR design before W09. Measured comparison is distinct from the controlled ground-truth proof and does not claim original analogue truth. | Acceptable after minor C1-01/02 corrections; no major W01/W02 duplication. |
| 03 | Theory quantiser convention/residual; both notebook cells 3–10; assessment Q1/Q2/Q4/Q6 | Keeps timing fixed while altering amplitude bins; no sampling theorem retaught. Midpoint convention and overload are consistent across prose, code and numerical stimuli. Requantised measured signal is explicitly an added degradation, not an original ADC-resolution test. | Acceptable after minor C1-02/03. W04 owns statistical characterisation. |
| 04 | Theory finite-record definitions and local support; both notebooks cells 5/7/9; assessment Q4–Q7 | Owns mean/RMS/SD/crest and local-RMS description. A supplied cumulative-sum helper avoids introducing convolution before W05. No FFT, correlation, trend model or formal alarm threshold. W12 must use timestamped slow records rather than repeat this waveform exercise. | Acceptable after minor C1-02/04; productive support for W12/W13. |
| 05 | Theory LTI assumptions, convolution modes and centroid; both notebooks cells 5/7/9; assessment Q2–Q7 | Clipping from W03 is retrieved as an LTI counterexample, not retaught. W04's mean is a processing operator here, with input/output response and boundary consequences rather than amplitude descriptors. No frequency-response design. Valid times use causal endpoints consistent with W04, but different transformation and objective. | Acceptable after minor C1-05; W09 must advance to specifications/response and W14 to multi-method fidelity. |

## Cross-week overlap audit, first five weeks

| Pair | Actual overlap | Productive or redundant? | Ownership/action |
|---|---|---|---|
| W01/W02 | Ts, n/fs, duration and nominal timing | Productive: W01 constructs a plot; W02 makes acquisition/alias decisions. Avoid redoing W01 plotting instruction as a full lecture. | W01 owns time-axis construction; W02 sampling adequacy. |
| W01/W03/W04/W05 | Metadata, units and observation-versus-diagnosis reminders | Productive: a recurring scientific practice, not a repeated primary technical lesson. Each primary task changes. | Brief routine loader/metadata check; preserve it rather than removing necessary provenance. |
| W02/W03 | Sampling versus quantisation and rate-versus-bits distinction | Productive retrieval. W03 Q2 directly checks a common confusion, without reteaching aliasing. | W02 time discretisation; W03 amplitude discretisation. |
| W03/W04 | Quantisation residual versus noise/spread | Productive distinction provided C1-03 keeps statistical model supporting. | W03 deterministic representation; W04 finite-record descriptors and noise objective. |
| W04/W05 | Averaging, windows, full support and edge times | Productive: W04 computes nonlinear local RMS of one signal; W05 predicts output of a linear fixed weighted-sum system. Actual notebook helpers differ; no repeated rolling-RMS exercise in W05. | W04 descriptors/local RMS; W05 convolution/LTI and imposed response. |
| W05/W09–10 | Finite average and impulse response | Not yet fully reviewable. W05 stops before response/specifications; actual source respects that boundary. | W09 response/specifications, W10 recursion/stability. Recheck actual later files. |
| W04/W12; W11/W12 | Moving descriptors and autocorrelation | Later packages not yet reviewed in this batch. No final pair approval asserted. | W12 must own timestamp/gap/trend investigation and retrieve W04/W11 definitions. |
| W06/W07–08; W07/W08; W09/W10; W09–10/W14; W13/W14 | High-risk planned pairs | Pending actual artefacts; Phase 1 intended boundaries are not evidence of later compliance. | Append after review of W06–14. |

## Source/data reuse judgement

One shared authentic Paderborn record reduces logistics and establishes continuity. Its five uses are materially different: inspection (W01), deliberately protected/unprotected rate reduction (W02), added amplitude degradation (W03), descriptor comparisons (W04), and imposed causal-system output (W05). Controlled references also differ: six-point time grid, tone ambiguity, PV bin/range scenario, two-point RMS identity, and pulse convolution. No identical Python task is reused under a new title. Synthetic data are appropriately necessary for known ground truth, while native measured amplitudes are never converted into unsupported SI acceleration.

## Pass 2 requirements

Re-read changed files plus adjacent-week dependencies; close each ID only against actual revised text/code. Record any newly identified issue separately. A second unchanged approval label cannot count as substantive review. Append W06–14 Pass 1 before making a course-wide duplication verdict. F owns execution evidence; C will not mark blocked kernel execution passed. The user’s overall two-pass, scoring and mandatory gates remain intact.

## Batch 2 — Weeks 06–10 (actual artefacts inspected)

All eight required files and every source cell of both notebooks read for each of Weeks 06–10, version 0.2 author development. W08's additional prepared STFT comparison is referenced in the actual notebook assertions and lecturer notes. This review does not execute the fixture or certify download provenance. Earlier five minor IDs remain open until revised material is re-read.

### Additional actionable findings

| ID | Week / exact file and section | Severity | Specific finding and reason | Action / owner | Pass 2 status |
|---|---|---|---|---|---|
| C1-06 | W07 Lecturer_Notes.md, `F. Guided Python investigation`, opening paragraph | Minor | Ad-hoc unpinned pip command differs from central tested installation instructions and omits shared-loader pandas from the command (although following prose mentions it). | B7/lead: use central requirements command as in W06/W09; retain informative library list. | Pending actual revision inspection |
| C1-07 | W08 Lesson_Plan.md, prerequisite paragraph (`Reuse W7 output`), outcome 2 | Minor | The actual W07 output is MIMII audio density spectrogram, whereas W08 supplies a new Paderborn STFT magnitude fixture. Method reuse is appropriate but it is not reuse of the earlier output. Changed units/normalisation need a deliberate handoff. | B8/lead: say “reuse the fixed-window method established in W07 via a supplied same-excerpt comparison”; explicitly identify PSD in W07 versus supplied amplitude magnitude in W08, with independent colourbars and no numerical cross-normalisation claim. No extra STFT implementation by students. | Pending actual revision inspection |
| C1-08 | W09 Lesson_Plan.md, prerequisites (`W6 spectra/dB`) | Minor | W06 uses linear amplitude/log-y density but does not introduce the dB ratio convention. W07 introduces density10log; W09 itself correctly introduces amplitude20log. Attribution to W06 creates an inaccurate prerequisite. | B9/lead: attribute spectral/complex magnitude to W06, density-ratio dB to W07, and identify amplitude-ratio20log as the new W09 application. Retain its worked0.5→−6.0206dB example. | Pending actual revision inspection |

No new critical/major integration defect in W06–10. Mathematics/source/code specialists must independently judge their specific domains; this integration result does not waive those gates.

### Per-week evidence and productive progression

| Week | Exact substantive evidence inspected | Boundary/ownership judgement | Result |
|---|---|---|---|
| 06 | Theory one-sided gain/density; both notebook cells4–9; Lesson_Plan10–50min; assessment1–7 | W04 RMS is retrieved as mean-square reference, not taught again. W06 introduces complex magnitude once, correct real-FFT endpoint conventions, duration/leakage and one Welch view. It makes no time-local event claim or STFT implementation. Controlled references are software checks, not additional industrial cases. | Acceptable; no C revision required. W07 should inherit this scaling vocabulary. |
| 07 | Theory window/hop/colour definitions; both notebook cells1/5/7/8/10; assessmentQ2/Q4/Q7 | Uses established FFT rather than deriving it again. New decision is fixed-window timing/frequency compromise; hop change keeps window support fixed. New MIMII signal is honest about mixed background and lacks a promised run-up. Equal panel limits and common density reference preserve comparison conventions. | Acceptable after C1-06. No redundant W06/W07 task. |
| 08 | Theory scale/pseudo-frequency/boundaries; both notebook cells3/5/6/8/10; assessmentQ2/Q5–7 | Supplies STFT comparator rather than making students implement second transform. New core is scale-frequency choice, scale-dependent duration and boundary exclusion; magnitude is not PSD and labels explicitly distinguish them. Same-data fixture assertion prevents comparing different excerpts. No DWT/reconstruction/denoising topic expansion. | Acceptable after C1-07 wording correction. W07/W08 overlap is a productive method-choice comparison. |
| 09 | Shared specification in Lesson_Plan; Theory response/delay; both notebook cells3/5/7/9; assessmentQ4–7 | Retrieves W05 convolution briefly, then advances to pass/stop requirements, coefficient design, actual response and delay acceptance. W08's analysis is not repeated: this week intentionally alters data. One Hamming FIR only. Educational bandwidth is not presented as producer-approved diagnostic optimum. | Acceptable after C1-08. No duplicate W05 averaging exercise. |
| 10 | Shared spec/LOs; Theory recursive SOS and supporting stability/delay; both notebook cells3/5/7/9; assessmentQ4–7 | Reuses exact W09 edges64kHz/2kHz/5kHz/1dB/40dB/2ms and supplied101-tap FIR comparator. New work is recursive implementation, actual poles, SOS, varying phase and settling. FIR regeneration is a fixed comparator, not second student design task. Offline forward-backward remains supporting caution without mandatory second algorithm. | Acceptable; no C revision required. W11 can retrieve waveform-distortion caveat. |

### High-risk overlap decisions updated

| Pair | Actual repetition | Productive distinction and retained boundary | Status |
|---|---|---|---|
| W06/W07 | Hann window, FFT bins and PSD density | W06 asks which global frequencies/mean-square distribution; W07 asks when, adding L/H/support and display-density decisions. It does not repeat whole-record scaling code. | Acceptable |
| W06/W08 | Frequency interpretation and transform magnitude | W08 adds scale-dependent pseudo-frequency and implementation-specific coefficient magnitude; no FFT derivation or amplitude-scaling lecture repeated. | Acceptable |
| W07/W08 | Time-frequency panels and brief-activity interpretation | W07 changes fixed window/hop on audio; W08 compares same-excerpt supplied STFT with one CWT and concentrates on scale/boundaries. Changed normalisation is explicitly cautioned, though C1-07 handoff wording must be corrected. | Acceptable after minor correction |
| W09/W10 | Requirements, response check, causal pulse/measured overlays | Shared specification/data make controlled comparison meaningful. New algorithmic decision is constant-delay finite response versus compact recursive SOS with varying delay. Both retain raw data and avoid asserting that filtered high-frequency content was noise. | Acceptable |
| W09–10/W14 | Filtering and transient risk | Actual W14 not inspected yet. It must use supplied filters and add explicit enhancement/fidelity criteria, rather than redoing design. | Pending W14 |

All five have complete A–J mapping, equations/application/assessment files with explicit numerical stimuli. This confirms presence and integration, not the mathematics review, constructive-alignment marks or feasibility score owned by other reviewers. Broader repeated healthy-bearing data remain productive because questions change; W07's measured acoustic case also provides variety without forcing superficial connections to every elective.

## Batch 3 — Weeks 11–14, actual final-development artefacts

Read all eight required files and every source cell of both notebooks for Weeks11–14, including actual D/I, H and J revision sections. Notebook references are zero-based. These completed packages, rather than Phase1 proposals, support the decisions below. No weekly files edited by C.

### Additional actionable findings

| ID | Week / exact file and section | Severity | Finding and concrete correction | Recheck |
|---|---|---|---|---|
| C1-09 | W12 Lesson_Plan/Lecturer_Notes J revised core rule; both notebooks cell0; corresponding Review_Report J entry | Minor | Rule requires “one actual missing timestamp,” while actual audit has all10080 timestamps at60s spacing and two missing readings. Require “one actual timestamp with a missing measurement; separately report whether any grid timestamps are absent.” This reinforces rather than undermines the lesson's central distinction. | Lead notified; inspect actual correction in Pass2. |
| C1-10 | W12 Lecturer_Notes F first paragraph | Minor | Ad-hoc install command still diverges from the course's pinned requirements workflow. Replace with central requirements from course root, keeping week dependency list informational. | Lead notified; inspect actual correction in Pass2. |
| C1-11 | W14 Lesson_Plan80–110 row (`W13 feature selection reused`), integration handoff; Theory frozen criterion row | Minor | Actual W13 uses local RMS/crest with two-feature raw-MAD max score and calibrated q=6. W14's optional peak/std(original)>8 is a different demonstration, not the exact same detection pipeline. Concept reuse is appropriate but requires an explicit transfer sentence. Say W13's principles of physical feature preservation and frozen reference/rule are reused; W14 does not rerun or validate the W13 screen. Do not add MAD implementation to W14. | Lead notified; inspect actual correction in Pass2. |

No critical/major integration defect in actual W11–14. The minor W14 distinction prevents an unsupported end-to-end claim without adding workload.

### Per-week substantive evidence

| Week | Actual evidence checked | Unique purpose and integration decision |
|---|---|---|
| 11 | All A–J files; Theory explicit correlate(x,y), overlap score and−k/fs; notebooks supplied bounded_similarity and nonperiodic−17 reference, actual measured source→constructed64sample copy; assessmentQ4 explicitly illustrative | Owns signed alignment and plausible lag bounds. Reuses MIMII audio for a new timing question, not STFT, and distinguishes measured source from constructed second channel. W9–10 waveform distortion is retrieved as a limitation. J makes custom loop supplied instrument code. No trend/ACF algorithm lesson. Acceptable. |
| 12 | All A–J files; timestamp/coverage Theory; notebook source audit of10080 rows/twoNaN, trailing30/60min, complete720min suppliedACF; assessmentQ1/Q4/Q5/Q7; J core rule | New purpose is timestamp integrity and coverage on genuine slow kW data. W4 means are reused without descriptor rederivation; W11 correlation becomes a supplied persistence plot, not another cross-sensor delay task. ACF and slope are explicitly supporting/run-only after J revision. Domestic source is not called PV/plant data. Acceptable after C1-09/10. |
| 13 | All A–J files; complete recording split; notebooks features/fit_reference/calibration/frozenq/evaluation; actual six-recording assessment table; H data-role diagram | Owns reference/threshold/evaluation separation, guardedMAD and cautious anomaly flags. W4 RMS/crest are retrieval; W12's operating/support discipline transfers to new sample-indexed recordings, not fake continuity in household data. No ML survey, trend or denoising. Dependent windows and specimen confounding disclosed. Acceptable. |
| 14 | All A–J files; common-interior/reference Theory; notebooks preservedx/injectedspikes/suppliedFIR/median3,7,RMSE/localretention and useful-impulse erasure; J two-metric core and H table order | Synthesis is a physical fidelity decision, not another FIR design. New median is one bounded nonlinearity comparison. Preserved original is honestly limited reference. Causal shift is offline alignment, not free latency. Useful impulse erasure tests physical-information loss. Optional fixed-peak flag transfers frozen-rule discipline, but is a different screen from W13. Acceptable after C1-11 clarification. |

### Complete seven-pair duplication verdict on actual packages

| Required pair | Actual repeated material | Productive advancement / why not redundant | Verdict |
|---|---|---|---|
| W4/W12 | Means and local-window summaries | W4 native vibration amplitude/finite-record descriptors; W12 validated timestamps, minute-average kW, missingness and complete-duration coverage. Separate source, question and output. | Acceptable |
| W6/W7–8 | Transform/frequency/window vocabulary | W6 global FFT/oneWelch; W7 time-indexed fixed windows; W8 scale-dependent CWT with supplied same-excerpt comparator. W7/8 do not rebuild FFT scaling. | Acceptable |
| W7/W8 | Time-frequency maps and localisation | W7 L/H/support onMIMII density; W8 wavelet scale/pseudo-frequency/edge masks onPaderborn magnitude. STFT fixture is provided, not another compulsory implementation. | Acceptable |
| W9/W10 | Same spec, signal, response plots and pulse | Controlled comparison isolates finite symmetric FIR versus compact recursiveSOS, numerical stability and varying phase. W10 does not make FIR design a second task. | Acceptable |
| W11/W12 | Correlation/dependence | W11 signed interrecord timing with matched overlap; W12 supplied self-correlation of complete slow segment for persistence. Normalisations explicitly defined, not silently assumed identical Pearson conventions. | Acceptable |
| W9–10/W14 | Filter output and transient cautions | W9/10 accept a declared analysis-band specification; W14 changes objective to preservation versus known added contamination and evaluates original-relative error/useful-event retention. Filters are supplied. Rejecting smoothing inW14 does not invalidate band acceptance inW9/10. | Acceptable |
| W13/W14 | Physical features, reference and frozen criterion | W13 develops/evaluates rawMAD screen; W14 asks if enhancement destroys useful recorded information, with a distinct optional peak criterion. Principle transfer is valuable; no claim of re-evaluating exactW13 detector permitted. | Acceptable after C1-11 explicit handoff |

### Canonical map deltas needed before final release

The planning maps must now describe the executed teaching choices. Update canonical/root and00_Curriculum copies consistently; avoid leaving `proposed`/`not yet authored` as current release truth.

| Week | Actual source/operation to record in final canonical map |
|---|---|
| 01–06 | Paderborn healthyK001 measured vibration, native amplitude/calibration unverified, nominal64kHz; distinct inspection, alias-transfer, requantisation, descriptors, convolution, FFT/Welch tasks. Synthetic exact references clearly separate. |
| 07 | MIMII public1.0 id00 normal6dB valve audio, channel0/32768 digitalFS,16kHz. Fixed-window spectrogram density FS²/Hz, display10log10 relative1FS²/Hz. No invented motor run-up. |
| 08 | Paderborn4096sample selected excerpt, mean removed, CWT coefficient magnitude/library normalization. Supplied *new same-excerpt* STFT magnitude fixture, not W07 audio output/PSD. Onecmor family; noDWT. |
| 09–10 | Exact shared64kHz/0–2kHzpass/5kHzstop/1dB/40dB/2ms criterion. FIR101Hamming3500Hz versusButterworthSOS. Record constant versus varying group-delay ownership. |
| 11 | MIMII measured excerpt and explicitly constructed64sample positive-gain/offset delayedcopy. No physical arrival pair or propagation claim. |
| 12 | UCI domestic active-power first10080rows, minute-averagekW, two missing measurements at retainedtimestamps, no timezone inference. Complete trailing30/60min summaries; suppliedACF. NotPV/plant data. |
| 13 | SixPaderbornK001/KA01 recordings; fithealthy1/calibratehealthy2/freeze/evaluatehealthy3+damaged1–3; twofeatures/localdemean/rawMAD. Notindependentmachine validation. |
| 14 | Paderbornfirst1s + seeded sparseeducationalspikes; fixedW09FIR versusmedian3/7; original-relativeRMSE and localexcursionretention core. Different optionalpeak/stdcriterion, frozen8; notW13MADpipeline. |

Keep median filtering's first introduction inW14 in the Concept Ownership Matrix. Mark fixed-windowSTFT introducedW7/retrieved via suppliedW8fixture; rawMAD/referencecalibration introducedW13/frozen-rule principle reinforcedW14. Confirm onlyfourCLOs and120minutes after synchronising map wording. These are documentation finalisation tasks, not requests for new course topics.
