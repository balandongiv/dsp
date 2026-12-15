# H — Student comprehension simulation, pass 1

Reviewer role H; 15 October 2026. Read REVIEW_PROTOCOL, COURSE_MASTER v0.2, approved TOPIC_BOUNDARIES, actual Lesson_Plan.md, Theory_and_Equations.md and Student_Notebook.ipynb for every week. Notebook cell indices below are zero-based JSON indices. Inspected generated student figures in Code_Validation/fresh_process across all 14 weeks: time/zoom, rate reduction, quantisation transfer, RMS comparison, convolution, FFT/PSD, spectrogram, scalogram/STFT, FIR output, IIR pulse/output, correlation, ACF, anomaly screen and useful-impulse retention. These are fresh-process outputs; H does not certify fresh-kernel execution or actual student mastery.

Diagnostic profile: foundational physics/algebra/calculus and introductory Python; no advanced DSP. All timing judgements assume prepared working environment/data and supplied functions, with no additional compulsory lab. No critical or major comprehension failure established in this pass. Several concrete minor scaffolding/visualisation improvements below should be implemented before pilot. Conditional feasibility is not an empirical timing measurement. Assessment-bank questions are not all assigned during the contact block.

## Week 01 — Measurement before algorithms
**Five likely questions:** (1) What is a measurand? (2) Why are these native values not acceleration? (3) Is sample number a time? (4) Why does the last point differ from N/fs? (5) Does zooming improve the instrument?

**Three misconceptions:** more decimals imply greater accuracy; a jagged machine trace proves damage; the line between samples is observed continuously.

**Two exact difficult parts:** Theory, “Supporting: duration conventions,” distinguishes two durations differing by one sample; Student cells 5–6 require interpreting a clock convention while also learning array indexing. Theory, “Supporting: calibration,” introduces sensitivity V/U and uncertainty before students know their own source calibration.

**Finding H01 — minor:** keep six-sample timeline visible beside Student cell 6; explicitly call calibration an optional supplied-model example and ask for one unit cancellation, rather than an additional measurement conversion task. Existing cell 9 handover appropriately separates observation from diagnosis.

**Comprehension check:** At 1 kHz, what time is x[3], and can the native trace be labelled m/s²? **Answer:** 0.003 s; only if applicable calibration/quantity metadata support it.

**120-minute judgement:** feasible provisionally; one investigation and simple plotting. Keep calibration supporting, not an extra practical.

## Week 02 — Sampling ambiguity
**Five likely questions:** (1) Why can 180 Hz look like 20 Hz? (2) Why not exactly twice the maximum frequency? (3) Does a longer record solve aliasing? (4) Why can software filter before rate reduction but not before the original ADC? (5) How do I choose a practical rate?

**Three misconceptions:** smooth plotted curves prove slow motion; more total samples fix insufficient rate; later low-pass filtering restores original aliases.

**Two exact difficult parts:** Theory “Real-tone alias magnitude” uses modulo syntax unfamiliar to beginners; Student cells 6–7 juxtapose an original digital recording and two reduced versions, requiring students to distinguish two different acquisition stages.

**Finding H02 — minor:** beside cell 7 show a three-stage arrow statement: original ADC (history unknown) → digital prefilter → discard samples; keep the integer nearest-multiple calculation as the hand method, with modulo a supplied implementation. This prevents a correct result being remembered with an incorrect causal explanation.

**Comprehension check:** 900 Hz at 1 kHz appears at what magnitude, and where must protection act? **Answer:** 100 Hz; before the original ADC, or before any subsequent rate reduction to avoid new aliases.

**120-minute judgement:** feasible provisionally, provided resample_poly remains a supplied operation rather than filter-design instruction.

## Week 03 — Range versus code width
**Five likely questions:** (1) Why divide by 2^b rather than 2^b−1? (2) Why does zero reconstruct above zero? (3) Can more bits fix clipping? (4) Is half a step the instrument accuracy? (5) Is the measured transfer really PV data?

**Three misconceptions:** all quantisers include both endpoint output levels; nominal bits determine total accuracy; quantisation error is always random white noise.

**Two exact difficult parts:** Theory “declared quantiser convention” combines floor, half-open intervals and midpoint reconstruction; Student cell 6 zoom contains a 20 mV change superimposed on a varying sine, so the change is not a flat two-level comparison.

**Finding H03 — minor:** add a short cell-2 worked bin line 0≤x<1 → code0 → 0.5V for the four-bin model; explicitly tell students the sine remains present in the zoom and not to infer independent change-detection reliability. Core excludes the uniform-error statistical model appropriately.

**Comprehension check:** Four bins across [0,4)V reconstruct x=4V as what and with which status? **Answer:** last-bin midpoint 3.5V, overload flagged; the non-overload error guarantee is inapplicable.

**120-minute judgement:** feasible provisionally with the measured requantisation treated as brief transfer, not a second acquisition-design exercise.

## Week 04 — Variability versus noise
**Five likely questions:** (1) Why are RMS and SD different? (2) When is mean removal justified? (3) What does crest factor add? (4) Why does local RMS start late? (5) Which fluctuations are actually noise?

**Three misconceptions:** every deviation is sensor noise; SD is uncertainty of the mean; moving-window outputs are independent measurements.

**Two exact difficult parts:** Theory equation table “R²=μ²+σ₀²” requires the same denominator convention; Student cells 7–9 require relating complete-window support, endpoint timestamp and two different output lengths.

**Finding H04 — minor:** have students annotate one 20 ms support ending at a selected timestamp on the existing overlay before discussing the maxima. Keep ddof=1 as recognition only, as the current theory already specifies. The plotted overlay visibly supports the longer-window smoothing comparison.

**Comprehension check:** For [2,4]V, give raw RMS and record SD; is larger RMS proof of damage? **Answer:** √10V and 1V; no, operating state/reference/calibration are needed.

**120-minute judgement:** feasible but close to the core concept limit: mean/RMS/SD plus crest and windowing. Do not add noise-colour theory.

## Week 05 — A response spreads events
**Five likely questions:** (1) What is an impulse? (2) Why does one input value create several outputs? (3) What is time invariance? (4) Why is full output longer? (5) Why is argmax not the delay of a flat response?

**Three misconceptions:** impulse response is sensor noise; full convolution creates observed data beyond the record; the first largest output gives universal system delay.

**Two exact difficult parts:** Theory finite-convolution sum uses x[n−k] and zero extension; Student cell 9 computes centroids while switching between 1 kHz reference and 64 kHz measured clocks.

**Finding H05 — minor:** before cell 9 state the exercise asks for a geometric weighted centre of an isolated positive response, not a general peak-delay formula. Require students to write both rates beside the two printed millisecond values. Existing ownership clarification correctly reserves phase/group-delay theory for W9.

**Comprehension check:** A 3V one-sample pulse through three equal weights has what peak and support? **Answer:** 1V for three samples, with the isolated response centre shifted one sample; not an unchanged impulse.

**120-minute judgement:** feasible with the physical card/array demonstration and no derivation of the general LTI representation.

## Week 06 — Whole-record spectral descriptions
**Five likely questions:** (1) What is a complex FFT number? (2) Why are endpoints not doubled? (3) Is the tallest PSD value a vibration amplitude? (4) Does padding improve resolution? (5) Why does Welch look different from the FFT?

**Three misconceptions:** FFT and PSD ordinate numbers are comparable; denser bins create new resolving information; a peak identifies its physical cause.

**Two exact difficult parts:** Student cells 4–5 put a general helper and DC/Nyquist/odd-length/PSD integration assertions together; Theory “density estimate and Welch average” changes N from full-record length to segment length and adds averaging/window-square normalisation.

**Finding H06 — minor, priority:** explicitly label helper and reference assertions supplied verification machinery. Add a three-row student comparison table: amplitude spectrum → U peak; PSD → U²/Hz; bin spacing → Hz. Ask students to check one known 50 Hz tone rather than explain every endpoint test line during the practical. The current lesson already excludes derivations, but the student scaffold should say what to read versus simply run.

**Comprehension check:** A one-second acquired record zero-padded fourfold has what change? **Answer:** transform evaluation grid becomes four times denser; acquired duration and inherent resolving information do not increase.

**120-minute judgement:** feasible provisionally but highest early-course cognitive load. Preserve the single measured investigation; avoid assessing phase algebra or PSD normalisation derivations.

## Week 07 — Fixed-window time-frequency analysis
**Five likely questions:** (1) Is a column one instant? (2) Does overlap increase resolution? (3) Why does a long window smear timing? (4) What is the dB reference? (5) Does a bright stripe identify valve leakage?

**Three misconceptions:** hop equals independent timing accuracy; colour equals calibrated sound pressure; a normal file label identifies every acoustic event.

**Two exact difficult parts:** Theory parameter choices separates L, H, overlap and frequency grid; Student cells 7–8 compare density heights under changed window lengths and a clipped common colour range.

**Finding H07 — minor:** require an explicit frame-support sketch for the 128 ms window before interpreting its centre time; have students identify one saturated/clip-limited colour region so equal colour is not taken as equal exact density. Existing common colour limits and non-SPL labels are good safeguards.

**Comprehension check:** L1024/H256/fs16000 gives which durations? **Answer:** 64 ms support,16 ms column spacing; overlap does not turn support into 16 ms independent resolution.

**120-minute judgement:** feasible provisionally; chirp test remains short validation, not another investigation.

## Week 08 — Multiscale localisation
**Five likely questions:** (1) Is scale a frequency? (2) Why is large scale slower? (3) Why shade edges? (4) Can CWT and STFT colours be compared? (5) Does a short burst prove an impact defect?

**Three misconceptions:** scale equals Hz; CWT removes the time-frequency tradeoff; coefficient magnitude is a calibrated PSD.

**Two exact difficult parts:** Theory sample/pseudo-frequency conversion normalises target frequency by fs rather than Nyquist; Student cell 8 compares CWT magnitude with an STFT magnitude fixture although W7 introduced PSD/dB spectrograms.

**Finding H08 — minor, priority:** add an explicit bridge immediately before cell 8: same W7 windowing idea, but fixture is magnitude instead of the W7 density display; separate normalisations, so compare locations/support only. In cell 10 ask students to report that excluding 1–2kHz reduces the common margin by narrowing analysis, not by improving those omitted frequencies. Existing 8 ms conservative shading is visibly useful and is correctly not a significance cone.

**Comprehension check:** With this wavelet centre≈1 and fs2000, scale20 corresponds to what, and what does doubling scale do? **Answer:** approximately100Hz; approximately50Hz and longer analysis support.

**120-minute judgement:** feasible with one family and supplied STFT. No DWT/denoising/family survey can be added.

## Week 09 — FIR compliance and delay
**Five likely questions:** (1) Are taps the same as order? (2) Is cutoff the passband edge? (3) Why is delay50 but startup100? (4) Does a lower output RMS prove improvement? (5) Does more taps always help?

**Three misconceptions:** finite response means zero latency; discarded high-frequency content is necessarily noise; graph shifting removes causal latency.

**Two exact difficult parts:** Theory shared specification uses pass, transition and stop edges alongside a different firwin cutoff; Student cells 5/7 juxtapose an impulse peak delay with a zero-state measured-record startup region.

**Finding H09 — minor:** put a one-line comparison beside cell 7: 50samples=coefficient centre delay;100samples=missing full measured history; neither determines every arbitrary peak time. Preserve the existing colour-coded specification and mention 201tap trial remains one design method.

**Comprehension check:** 101 symmetric taps at64kHz have what constant delay? **Answer:**50samples=0.78125ms where group delay is defined; complete measured prehistory requires100 prior sample positions.

**120-minute judgement:** feasible provisionally; supplied complex two-tone assertion is verification, not an additional coding skill target.

## Week 10 — Compact recursive implementation
**Five likely questions:** (1) How can an infinite response use finite memory? (2) What is a pole? (3) Why use SOS? (4) Why is the cutoff not2000Hz? (5) Why cannot one shift align all frequencies?

**Three misconceptions:** stable means undistorted; IIR infinity means infinite storage; minimum order is automatically the best physical choice.

**Two exact difficult parts:** Theory poles/transfer model introduces z and roots despite no transform prerequisites; Student cell 5 supplies unwrapped phase/numerical derivative for group delay, while cell 9 changes design requirements without performing all timing tests again.

**Finding H10 — minor:** explicitly mark the z-plane product and gradient internals lecturer interpretation material, not student computation requirements. In cell 9 require the answer “changed design not yet accepted; delay/transient checks pending” before recommending it. Current text already cautions that magnitude compliance alone is insufficient.

**Comprehension check:** A stable IIR meets magnitude requirements but gives different passband delays. Is a single shift a general correction? **Answer:** no; frequency-dependent phase can reshape transients, requiring task-specific checks.

**120-minute judgement:** feasible only with supplied SOS/design/gradient functions and recognition-level poles; no algebraic pole design or forward–backward practical.

## Week 11 — Signed relative timing
**Five likely questions:** (1) Why is the lag negative for a delayed second channel? (2) Is score1 a probability? (3) What if the true lag is outside the search? (4) Why demean? (5) Is the result sound travel time?

**Three misconceptions:** positive physical delay requires positive library lag; a high score implies causation; sample spacing is a confidence interval.

**Two exact difficult parts:** Theory normalisation uses globally centred overlapping pairs, not the familiar Pearson coefficient; Student cell 8 raw overlay includes a0.02FS offset and0.8 gain, which visually separates traces and makes timing comparison harder for novices.

**Finding H11 — minor, priority:** add a centred/gain-adjusted auxiliary overlay or a note explicitly directing timing judgement to the correlation graph rather than vertical proximity of raw traces. The raw figure remains valid acquisition context. Keep the sign reference before measured-copy estimation; do not add sub-sample methods.

**Comprehension check:** correlate(x,y) peaks at−64 at16kHz. Which channel is later? **Answer:**y later by4ms, under this argument convention; constructed timing is not propagation measurement.

**120-minute judgement:** feasible with bounded_similarity supplied as instrument-like code; students need not independently implement the normalisation loop.

## Week 12 — Time integrity before monitoring
**Five likely questions:** (1) Is an absent row the same as NaN? (2) Does reindexing recover measurements? (3) Why require all60 minutes? (4) Why is the first rolling value unavailable? (5) Does positive ACF prove a daily cycle?

**Three misconceptions:** sorting repairs all clock problems; rows always equal elapsed minutes; positive short-lag ACF proves periodicity or mechanism.

**Two exact difficult parts:** Theory duration-window membership is (t−W,t] rather than arbitrary row count; Student cell 5 full-week plotting hides the two missing values at ordinary display scale, although missing positions are correctly printed by cell3.

**Finding H12 — minor, priority:** ask for a brief timestamp-centred support sketch or a small gap zoom to show how a missing reading invalidates successive full windows. This is more educationally important than deeply reading the ACF segment-selection loop; retain ACF as a supplied diagnostic.

**Comprehension check:** One missing minute lies in a60-minute window. Under the class policy, is the summary valid or zero? **Answer:**unavailable/NaN; reindexing fills a position, not a measured value. A720-minute segment cannot establish a24-hour cycle.

**120-minute judgement:** feasible provisionally with ACF interpret-only and endpoint slope supporting; no forecasting/stationarity-test expansion.

## Week 13 — Baseline-relative screening
**Five likely questions:** (1) What differs among fit/calibration/evaluation? (2) Why use median/MAD? (3) Why stop at zero MAD? (4) Does score4 mean4SD? (5) Why does0/16 not prove safety?

**Three misconceptions:** random window splits create independent recordings; raw-MAD distance is a probability; damaged-label association proves a unique fault mechanism.

**Two exact difficult parts:** Theory score max over two features loses which feature caused the deviation; Student cells 7–8 use three healthy file roles and dependent within-record windows, demanding a deliberate separation of tuning and evaluation.

**Finding H13 — minor:** add one hand decomposition showing the two per-feature deviations before their maximum, and a compact fit→calibrate→freeze→evaluate diagram before cell7. Existing numerical worked example already supports this; the student notebook should make retrieval explicit. The actual plot separates the held-out labels clearly but is not deployment proof.

**Comprehension check:** S=4 and q=4 under strict> gives what, and may healthy3 tune q? **Answer:**no flag; no, it is held-out evaluation and retuning would invalidate that role.

**120-minute judgement:** feasible provisionally with two features only and supplied feature/score functions. Statistical generalisation is an interpretation limit, not another model.

## Week 14 — Fidelity before smoothness
**Five likely questions:** (1) Is the original a noiseless truth? (2) Why can lower RMS increase error? (3) Can median erase a real impulse? (4) Why align FIR offline? (5) Why keep the threshold frozen?

**Three misconceptions:** smoother means more accurate; an unchanged flag proves waveform preservation; denoising success on added spikes generalises to unknown field interference.

**Two exact difficult parts:** Theory distinguishes synthetic contamination error relative to a measured original from unknown physical noise; Student cell5 table includes global peak retention, local retention, timing, RMS, RMSE and flag, creating many possible competing criteria.

**Finding H14 — minor:** prescribe a decision-reading order before cell5: reference RMSE first, local useful-event retention/timing second, downstream unchanged flag third. State explicitly that no single number chooses the method for every task. The useful-impulse figure supplies strong diagnostic evidence that median can erase valuable information.

**Comprehension check:** Median removes a known added spike and an identical useful one-sample event. Is it automatically acceptable? **Answer:**no; physical purpose and retained-event requirements determine acceptability. Original-reference RMSE does not establish noise-free physical accuracy.

**120-minute judgement:** feasible provisionally with the fixed FIR and median3/7 only; table reading needs the allocated30-minute interpretation block.

## Pass-1 disposition
No empirical comprehension or classroom-time claim. All14 packages have a plausible novice path and exactly120-minute planned budgets; W6/W10 need careful supplied-code boundaries, and W14 needs ordered metric reading. Findings H06,H08,H11,H12 are priority minor revisions because they directly affect graph/code interpretation. Lead may implement all suggested scaffolds or document an evidence-based alternative. Pass2 must inspect actual changes and check every week, not merely copy this judgement. H does not supply a numerical quality score or certify dataset/code gates.
