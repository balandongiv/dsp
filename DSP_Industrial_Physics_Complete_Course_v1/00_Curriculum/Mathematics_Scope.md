# Final implementation note
The underlying specialist planning review below is retained for depth guidance. The final W13 lesson uses raw MAD and a course-authored maximum score, not Gaussian-scaled MAD. Actual weekly Theory_and_Equations.md files and G_Pass_1/2 supersede any preliminary alternative formula here. W14 uses one fixed linear filter versus median3/7; G actual reviews found no unresolved mathematical error.

# Phase 1 mathematics, scope and feasibility review

Status: recommendations for Lead approval, 15 October 2026. No notebooks or datasets have been executed or verified in this review. These are scope decisions, not complete lessons or evidence of student mastery.

## Recommendation

Retain all fourteen baseline titles. Narrow Week 8 to CWT interpretation, Week 12 to temporal structure and data integrity, Week 13 to a small transparent feature/threshold workflow, and Week 14 to comparative denoising validation using already taught filters plus a single median-filter alternative. Do not add forecasting, machine learning, wavelet denoising or adaptive filtering as compulsory content. A CWT lesson does not establish the DWT prerequisites needed for wavelet threshold denoising.

Use no more than two genuinely new equation families per ordinary week; recognise rather than derive transform definitions. Retain 35 minutes of guided Python and 20 minutes of interpretation within the 120 minutes. Weeks 6 and 8 are borderline and need prepared code and data. Dependencies and installation belong in a pre-course technical check, not hidden compulsory extra theory. Provide prepared local datasets and an offline notebook path; dataset download failure must not consume the lesson.

All equations below are candidate scope ceilings. E = essential (calculate/apply/interpret); S = supporting (recognise/interpret); A = optional advanced, excluded from the compulsory 120 minutes. U denotes the measured signal's physical unit, e.g. V or m/s². Index n, bin k, lag l, sample count N and tap count M are dimensionless. Sampling frequency fs is in Hz; time t, sampling period Ts and delay tau are in seconds. Any dimensionless plotted quantity needs a defined normalization or reference.

## Weekly equation and boundary register

### Week 1 — Measurement question, signal and processing chain

- **E:** x[n] = x_a(n Ts), Ts = 1/fs. x_a(t) is a continuous physical signal, x[n] its sampled representation, both U; n is the sample index. Explain the representation without teaching aliasing yet. Digitisation, calibration and finite bandwidth mean a real acquired sample is an approximation.
- **S:** x_meas[n] = s[n] + e[n], where desired component s and unwanted contribution e have units U. This is a useful additive model, not a universal decomposition; multiplicative drift or clipping violate the simple interpretation.
- Prerequisite scaffolding: arrays, plot axes, sensor output versus physical quantity; identify timestamp, unit, operating condition and question before choosing a technique.
- Primary investigation: inspect a measured vibration record and decide what information a time plot can and cannot provide. Teach neither fault diagnosis nor FFT details.
- **A / exclusions:** system identification, Fourier derivation, information theory, instrument circuit design. Do not calculate SNR here.

### Week 2 — Sampling and aliasing

- **E:** fs > 2 f_max for ideal reconstruction of a strictly baseband band-limited continuous signal with highest nonzero frequency f_max (Hz). Distinguish Nyquist frequency fs/2 from Nyquist rate 2 f_max. Equality is unsafe for a general classroom sine with unknown phase. Real acquisition needs analog anti-alias filtering and a transition margin chosen from useful bandwidth and attenuation, not an arbitrary universal multiplier.
- **E:** f_alias = |((f + fs/2) mod fs) − fs/2| for a single sinusoid, Hz. At fs = 1000 Hz, f = 700 Hz appears at 300 Hz. Many true frequencies share that observation, so the original cannot be inferred from samples alone.
- Prerequisite: Week 1 indexing and sine period/frequency. Teach analog anti-alias protection here; later digital filtering cannot undo existing aliasing.
- Primary investigation: a controlled sinusoid before a measured signal resampling illustration. Downsampling measured data requires a digital anti-alias filter first; simply dropping rows is an intentional failure case only.
- **A / exclusions:** bandpass sampling, multirate filter-bank design, reconstruction proofs, jitter spectrum theory.

### Week 3 — Quantisation and resolution

- **E:** Delta = (V_max − V_min)/2^B for the specified ideal uniform B-bit ADC bin convention; Delta is V/count, B bits. A 0–10 V, 12-bit ADC has Delta ≈ 2.44 mV. Some endpoint code-to-voltage conventions use 2^B−1: document the actual instrument convention rather than treating the formulas as interchangeable.
- **E:** physical increment Delta_q = Delta/S, where sensitivity S has V/U, giving Delta_q in U. Distinguish increment from accuracy, uncertainty, repeatability and effective number of bits.
- **S:** quantisation error magnitude <= Delta/2 for rounding to the nearest level away from overload; sigma_q = Delta/sqrt(12) only with the approximate uniform, sufficiently decorrelated quantisation-error model. Clipping invalidates the bound.
- Prerequisite: Week 2 sampling, fractions, instrument range and calibration. Teach overload and dynamic range qualitatively.
- **A / exclusions:** deriving 6.02B+1.76 dB, ADC architectures, ENOB testing and dithering design. Those would overload the lesson.

### Week 4 — Whole-record descriptive statistics and noise

- **E:** mean mu_hat = sum(x[n])/N and RMS = sqrt(sum(x[n]^2)/N), both U. A nonzero mean contributes to RMS; RMS is not automatically noise amplitude or mechanical power.
- **E:** sample standard deviation s = sqrt(sum((x[n]−mu_hat)^2)/(N−1)), U, N > 1. Distinguish sample estimate from NumPy's population-standard-deviation default. Independence/stationarity matter to inferential uses, though the descriptive number remains computable.
- **S:** SNR_dB = 10 log10(P_s/P_e), where powers are proportional mean-square values in U² under compatible measurement conditions. 20 log10(A_s/A_e) is valid for corresponding RMS amplitudes. Without a clean signal/reference or justified model, true SNR is unknown.
- Prerequisite: Week 3 units/calibration. Primary investigation: compare vibration records under one known operating condition; distinguish drift, impulses and broadband-looking fluctuations.
- Boundary: whole-record summaries; a brief visual rolling-RMS preview is reinforcement only and belongs fully to Week 12. Preserve suspect spikes until physical cause is considered.
- **A / exclusions:** Gaussian-noise proofs, inference from PSD, stationarity tests and confidence intervals derived from autocorrelated samples.

### Week 5 — LTI response and convolution

- **E:** y[n] = sum_k h[k] x[n−k], discrete convolution. h is the discrete impulse response; for same-unit input/output h is dimensionless. In general h carries output-unit/input-unit. For a finite impulse response the sum contains finitely many nonzero terms. A discrete impulse is a unit sample, not an infinite physical force.
- **S:** linearity T(a x1 + b x2) = a T(x1) + b T(x2), and shift invariance T(x[n−n0]) = y[n−n0]. a,b are scalar weights. Predictive convolution requires an approximately LTI system, known initial-state treatment and matched sampling; saturating/drifting systems may fail.
- Prerequisite: Week 4 sums and physical measurement chain. Primary investigation: how a measured/specified sensor response broadens a short pulse; a three-tap moving average is a calculation illustration, not FIR design.
- **A / exclusions:** z-transform, Laplace derivation, deconvolution, full frequency-response theory. Transfer response previews must not duplicate Weeks 9–10.

### Week 6 — FFT and basic spectral estimation

- **S:** X[k] = sum_(n=0)^(N−1) x[n] exp(−j 2 pi k n/N); j²=−1. Explain complex magnitude as frequency-component representation; no hand calculation of complex DFT arrays. An unnormalised numerical DFT retains U with a sample-sum factor.
- **E:** f_k = k fs/N_FFT, bin spacing Delta_f = fs/N_FFT. Record duration T_record = N/fs. When N_FFT=N, Delta_f=1/T_record. Zero padding changes bin grid, not ability to resolve close components; true resolution depends on actual record duration, window and SNR.
- **E:** one-sided coherent-tone amplitude A_k = 2 |sum_n w[n]x[n]exp(−j2 pi k n/N_FFT)|/sum_n w[n], U, at positive-frequency bins other than DC and an included Nyquist bin. Do not double DC/Nyquist. Bin coherence and isolation are required for this simple peak estimate; off-bin tones leak and amplitude estimates require care.
- **S:** band mean-square ≈ sum_band Pxx(f_k) Delta_f, U², where Pxx is PSD in U²/Hz. Teach a supplied Welch call as averaging segmented periodograms; no derivation or estimator-comparison survey.
- Prerequisite: sampling, mean removal, additive noise, intuitive sinusoids; a five-minute complex-magnitude scaffold is needed. Primary: stable vibration segment, compare one amplitude spectrum with one Welch PSD. Fix Hann choice rather than surveying windows.
- **A / exclusions:** FFT algorithms, Parseval proof, AR spectra, confidence intervals, order tracking. This week is near capacity; spectral normalisation and leakage must have priority over a third spectral method.

### Week 7 — Fixed-window time–frequency view

- **S:** S[m,k] = sum_(r=0)^(L−1) x[mH+r] w[r] exp(−j2 pi k r/N_FFT). Window length L and hop H are samples; m frame index. Frame time depends on centering convention; teach the API's returned time array, not an assumed offset.
- **E:** T_window=L/fs, T_hop=H/fs, overlap fraction=1−H/L, frequency-bin spacing=fs/N_FFT. All time quantities seconds. More overlap creates a denser time grid, not independent observations or improved intrinsic time resolution.
- Prerequisite: all spectral interpretation is owned by Week 6. Primary investigation: changing-speed or intermittent measured vibration/acoustic event with short versus long Hann windows.
- Label colour as amplitude, PSD or dB relative to a stated reference according to actual calculation; |STFT|² is not automatically calibrated PSD. Mark partial/padded edge windows.
- **A / exclusions:** inverse-STFT proofs, dual windows, reconstruction constraints, reassignment and detection algorithms. Week 8 changes representation; it does not repeat the same spectrogram explanation.

### Week 8 — CWT transient representation

- **E:** f_pseudo = scale2frequency(wavelet,a)/Ts in Hz, a is scale in samples. The mapping depends on the selected wavelet and sampling period; scale itself is not frequency. Use one supplied complex Morlet configuration and a defensible restricted band.
- **S:** C[a,b] = (1/sqrt(a)) sum_n x[n] psi*((n−b)/a), a,b in samples, psi the dimensionless analysing wavelet, * complex conjugation. Explain stretched/shifted similarity, not integration or admissibility proofs. Coefficient units/normalization are implementation dependent; PyWavelets' discrete sample convention preserves U and is not calibrated power density.
- Prerequisite: Week 7 tradeoff and Week 5 convolution intuition. Primary investigation: one measured transient with a precomputed STFT comparator; vary only scale/frequency range. Shade a conservative edge region based on chosen wavelet support and scale; do not claim a universal cone-of-influence formula.
- **Critical scope warning:** CWT + DWT + wavelet-family survey + threshold denoising will not fit. CWT only, with aliasing at excessively small scales and edge contamination explicitly discussed. Return to transient preservation in Week 14 without introducing DWT.
- **A / exclusions:** DWT/filter banks, multiresolution proofs, wavelet packets, significance tests, reconstructed fault identification.

### Week 9 — FIR selection and delay

- **E:** y[n] = sum_(k=0)^(M−1) b_k x[n−k], reuse convolution; coefficients b_k dimensionless for same-unit filtering. Specify passband, stopband, transition region, allowable ripple and attenuation in Hz/dB before designing.
- **E:** tau_g=(M−1)/(2fs) seconds for a causal symmetric linear-phase M-tap FIR. At M=101, fs=1000 Hz, delay is 0.05 s. State symmetry and usable frequency region; an arbitrary FIR need not be linear phase.
- **S:** G_dB(f)=20 log10|H(f)| relative to unity gain. Inspect supplied frequency response; H is dimensionless. Zero response corresponds to negative infinite dB, requiring plotting floor only.
- Prerequisite: Weeks 5–6; group delay introduced through pulse alignment rather than phase calculus. Primary: one low-pass filtering specification with varied tap count.
- **A / exclusions:** optimal equiripple design, window derivations, multiband design. Use firwin and fs explicitly; firwin cutoff convention is half-amplitude (−6 dB), so do not substitute Butterworth's −3 dB interpretation.

### Week 10 — IIR efficiency and stability

- **S:** y[n] = sum_(k=0)^Q b_k x[n−k] − sum_(k=1)^P a_k y[n−k], a0=1; normalized dimensionless coefficients for same-unit signals. Explain feedback and state, not manual high-order coefficient calculation.
- **E:** for a causal rational discrete transfer function in a minimal stable realization, all poles satisfy |p_i|<1. Pole position is dimensionless. Recognise/test supplied poles; do not add z-transform derivations. Pole-zero cancellation can conceal internal instability in a nonminimal representation.
- **E:** Butterworth cutoff has |H(fc)|=1/sqrt(2), about −3.01 dB for a single pass relative to passband gain. Use second-order sections and inspect actual response; finite precision and high orders remain relevant.
- Prerequisite: Week 9 filter specifications and response; brief pole-location picture is supporting scaffold. Primary: compare a causal Butterworth SOS design with Week 9 FIR for the same specification.
- Forward-backward filtering is an offline option: zero phase does not imply unchanged amplitude; composite magnitude is |H|², doubles order, and has endpoint handling. It cannot be presented as causal real-time processing.
- **A / exclusions:** multiple IIR families, bilinear transform derivation, fixed-point implementation, notch design as an additional compulsory algorithm.

### Week 11 — Correlation and lag convention

- **E:** r_xy[l]=sum_n x[n] y*[n−l], SciPy correlate(x,y) convention; finite records use their supported overlap. Units Ux Uy before normalization. If y[n]=x[n−d] with positive delay d and distinct nonperiodic structure, correlate(x,y) peaks near l=−d; the delay of y relative to x is −l_peak/fs. Verify this reference case in code.
- **E:** tau_y=−l_peak/fs seconds; v=D/tau_y only in a justified propagation geometry with sensor separation D in m and known path. Do not infer speed from a generic correlated process pair.
- **S:** normalized correlation can be dimensionless after demeaning and explicitly defined normalization; overlap-based normalization differs from global normalization. Peaks at poorly supported edge lags need rejection/qualification.
- Prerequisite: Week 5 shift intuition, shared timestamps/fs, noise/offset. Primary: paired acoustic/transient signals; mean removal, plausible lag restriction and periodic ambiguity are mandatory.
- **A / exclusions:** causality inference, coherence, generalized cross-correlation, sub-sample estimators. ACF is introduced here and reused, not redefined, in Week 12.

### Week 12 — Temporal structure and integrity of slow industrial records

- **E:** trailing moving mean mu_M[n]=(1/M)sum_(k=0)^(M−1)x[n−k], defined only when the required observations exist under the declared missing-data policy; U. Distinguish centered offline smoothing from trailing causal summaries. Reuse RMS rather than adding it as a new formula.
- **E:** first difference d[n]=x[n]−x[n−1], U, versus rate d[n]/(t_n−t_(n−1)), U/s. These are different physical quantities; irregular timestamps prohibit treating index difference as a fixed rate.
- **S:** trend-plus-residual model x[n]=m[n]+r[n], U; estimated trend m is method dependent and may remove meaningful physical drift. ACF from Week 11 describes repeated temporal association and is not causal evidence.
- Prerequisite: Week 4 descriptive statistics and Week 11 ACF. Primary: one slow solar/process record, inspect timestamp gaps and operating regimes, compare whole-record and rolling summaries. Gap filling is a modelling choice with marked intervals.
- **Critical scope warning:** ARIMA, forecasting, seasonal decomposition, state-space models, advanced stationarity testing and full statistical time-series theory are excluded. Avoid re-teaching histogram/mean/RMS and cross-correlation. The new purpose is ordering, trend, gaps and rolling interpretation.

### Week 13 — Transparent anomaly indicators

- **E:** crest factor CF=max|x[n]|/RMS(x), dimensionless, denominator nonzero; offset convention must be stated. For vibration, remove offset only if physically justified. Crest factor depends on window duration, isolated spikes and acquisition saturation.
- **E:** robust score z_r=(f−median(f_ref))/(1.4826 MAD(f_ref)), MAD=median|f_ref−median(f_ref)|; dimensionless for same-unit feature f and reference. Constant 1.4826 calibrates MAD to Gaussian standard deviation, not a guarantee of normality. Define a zero-MAD fallback and compare matched operating conditions.
- **S:** false-positive rate FP/(FP+TN), dimensionless, requires independently labelled negative cases. Without labels, report flag rate, not false-positive rate or accuracy. Split reference/threshold-setting and evaluation periods; avoid overlap leakage.
- Prerequisite: previously taught RMS, spectra, rolling windows. Primary: at most three interpretable features (RMS, band mean-square, crest factor) and one reference-based threshold; choice defended against operating-condition change.
- **A / exclusions:** classifiers, clustering, PCA, deep learning, exhaustive feature libraries. Anomaly means deviation from reference, not confirmed mechanical fault; peaks/labels require independent engineering context.

### Week 14 — Denoising as a validation decision

- **E:** RMSE=sqrt(sum_n(y[n]−s_ref[n])²/N), U, where y is enhanced result and s_ref an independently known clean reference after justified alignment. Controlled corruption of a measured trace provides a pedagogical reference, but the original trace is not physically noise-free.
- **E:** peak retention ratio R_p=A_peak,out/A_peak,ref and timing error Delta_t=t_peak,out−t_peak,ref, dimensionless and s respectively; define event window, polarity and peak metric before use. Boundary regions and causal filter delay must be treated consistently.
- **S:** median y[n]=median{x[n−K],...,x[n+K]}, U for an odd centered 2K+1 window, explicitly offline. A median filter may remove real narrow impulses; noise reduction must be judged against the physical question.
- Prerequisite: Weeks 4, 8–10, 13; reuse supplied FIR and IIR designs with no redesign lesson. Primary: one corrupted measured transient, compare one previously taught filter with one median configuration and evaluate a tradeoff; an optional second familiar filter stays outside assessed core.
- **Critical scope warning:** no survey of adaptive filters, Wiener theory, Kalman filters, EMD or wavelet thresholding. No claim of real-data SNR improvement without an adequate reference/noise model. Lower residual variance or a prettier plot is insufficient evidence of better measurement.

## Exact 120-minute feasibility recommendation

For Weeks 1–5, 7, 9–13: motivation 15 + concepts 25 + mathematical interpretation 20 + guided Python 35 + interpretation task 20 + exit check 5 = 120 minutes. For Weeks 6 and 8: motivation 10 + concepts 25 + mathematical interpretation 15 + guided Python 40 + interpretation task 25 + exit check 5 = 120 minutes. For Week 14: motivation 10 + reused-method briefing 15 + validation mathematics 15 + guided Python 40 + tradeoff decision 30 + exit check 10 = 120 minutes. These are planning allocations, not measured delivery times.

Each practical must contain one load/inspect cell, one supplied central transform/filter operation, two parameter settings, no more than three essential figures, and a written physical interpretation. Provide troubleshooting cells that students run only when needed. Three application descriptions per week belong in lecturer background; only one is compulsory in class. New installation, multi-file parsing, lengthy downloads and programming algorithms from scratch make these budgets implausible.

## Missing foundations that need embedded scaffolds

1. Unit-aware calibration, timestamp integrity, clipping and sensor bandwidth start Weeks 1–3 and recur in every notebook.
2. Angular versus cyclic frequency: omega=2pi f is supporting notation in Week 6; keep API parameters in Hz with explicit fs.
3. Complex magnitude is a short Week 6 scaffold, not a complex-analysis prerequisite.
4. Decibels require a defined reference; amplitude and power conventions enter Weeks 4/6.
5. Finite-record boundaries are introduced by convolution in Week 5 and explicitly evaluated in Weeks 7–12/14.
6. Statistical stationarity is an intuitive stable-regime assumption from Week 4; Week 12 distinguishes changes in time. Do not require advanced stochastic processes.
7. Readable pandas/NumPy indexing and plotting can be supplied, but students must interpret dimensions and units. Electives are complementary, never assumed prerequisites.

## Source checks and limits

Official documentation was opened during this review; sources support software conventions rather than validating industrial adoption or learning-time claims. No software environment is certified here. The final code reviewer must record tested installed versions and pin dependencies; documentation was served as SciPy 1.18.0 at review time.

- SciPy Welch: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html — confirms segmented averaging and density U²/Hz versus spectrum U².
- SciPy ShortTimeFFT: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html — confirms hop, window, FFT-grid and boundary conventions. Choose a single supported teaching API and hide class construction in a prepared cell if necessary.
- PyWavelets CWT: https://pywavelets.readthedocs.io/en/latest/ref/cwt.html — confirms scale-to-frequency mapping, sampling-period interpretation, low-scale aliasing and sample-based coefficient convention. Do not label scalogram intensity PSD.
- SciPy FIR: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.firwin.html — inspect cutoff convention and linear-phase design restrictions.
- SciPy Butterworth: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html — inspect SOS recommendation and digital critical-frequency convention.
- SciPy SOS forward/backward filtering: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html — forward/backward operation, padding and offline boundaries.
- SciPy correlation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html — declared sum and lag sign must match the lesson and test.

## Readiness finding

The fourteen-topic structure is feasible as a selection-and-interpretation course with these exclusions. Weeks 6/8/12/14 require explicit scope control. Approval remains conditional on detailed weekly timing, verified data, independently executed demonstrations and two substantive review/revision passes in later phases; Phase 1 cannot award production-readiness scores.
