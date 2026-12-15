# Agent C — Phase 1 integration review

Status: PROPOSAL FOR LEAD APPROVAL. This is a scope review, not approval of lessons, datasets or code. All fourteen baseline topics are retained. No dataset or implementation has been verified in this review.

## Integration judgement

The sequence is viable for introductory applied DSP if each week owns one technical decision and one primary investigation. Weeks 8, 12 and 14 need explicit scope limits. Wavelets should be an introduction to CWT interpretation, not a survey of wavelet families and reconstruction. Week 12 should teach temporal organisation and dependence in slow industrial records, not general forecasting. Week 14 should compare enhancement choices against fidelity criteria, not repeat filter design or introduce source separation. Later introduction of wavelet threshold denoising, advanced forecasting or machine learning would overload the baseline.

The course's progression is: understand a measurement → acquire samples defensibly → quantify measurements and noise → understand processing systems → reveal frequency/time-frequency structure → isolate components → compare delayed signals → analyse evolution over time → construct defensible anomaly indicators → evaluate whether enhancement preserves the physical evidence.

## Approved-boundary proposal by week

| Week | Unique educational purpose and student decision | Major concepts and equation anchors | Prerequisites / forward dependencies | Primary investigation proposal | Explicit exclusions |
|---|---|---|---|---|---|
| 1 | Translate an industrial measurement question into a signal-processing workflow; identify what the data can answer | Signal, sensor, acquisition chain, analogue/digital, time axis t_n=n/f_s; physical quantity and units | Introductory physics and Python array/plot literacy; creates shared vocabulary | Inspect one measured vibration record and its metadata; ask what machine/context information is missing | Detailed sampling theory, FFT mathematics, algorithm surveys |
| 2 | Choose sampling and anti-alias requirements for the bandwidth of interest | f_s=1/T_s; band-limited sampling condition f_s>2B; folding into [0,f_s/2]; analogue anti-alias filtering | W1 units, time axis; supports W6–11 | Show how an apparent vibration frequency changes under insufficient sampling; controlled sinusoid for proof, real measurement for relevance | ADC resolution, digital filter design, claiming post-acquisition filtering can undo aliasing |
| 3 | Decide whether a measurement's amplitude resolution is sufficient | Ideal uniform step Δ=(x_max−x_min)/2^b under declared endpoint convention; rounding error bounded by Δ/2 absent overload; uncertainty vs resolution | W1 measurement chain, W2 sampling; supports noise interpretation | Quantise a recorded waveform at several ideal effective bit depths; examine small features and clipping | ADC circuit design; presenting nominal bits as instrument accuracy; mandatory derivation of quantisation-noise/SQNR formulas |
| 4 | Describe a finite record in time and distinguish offset, variation and short events | Mean; RMS=sqrt(mean(x²)); standard deviation; peak and crest factor; simple local RMS and its boundary loss | W1–3; provides features for W12–13 | Characterise a vibration record and compare physically defined intervals | Time-series trend/seasonality modelling; formal anomaly thresholds; correlation and PSD as new theory |
| 5 | Predict the effect of a simple linear processing system on a measured signal | Discrete shift, LTI assumptions; y[n]=Σ_k h[k]x[n−k]; finite convolution; moving-average impulse response; boundary handling and delay | W1–4 arrays and records; foundation for W9–10 | Apply an averaging system to a sensor response and show smoothing plus transient distortion | z-transform derivations, difference-equation stability proofs, design of FIR/IIR filters |
| 6 | Choose and interpret a whole-record spectral estimate | DFT/FFT operational meaning; f_k=k f_s/N; bin spacing vs resolving nearby components; window leakage; correctly scaled one-sided amplitude; one Welch PSD example as estimate of broadband power | W2 sampling; W4 amplitude/RMS; W5 systems helpful | Identify periodic vibration components and noise floor with declared units | STFT displays; extensive window catalogues; separate PSD-estimation survey; claims that zero padding adds information |
| 7 | Locate changing periodic content in time with a fixed-window analysis | Windowed DFT/STFT; window duration, hop and overlap; time-frequency tradeoff; spectrogram units | W6 FFT and leakage, W2 sampling; prepares contrast for W8 | Follow a changing rotation-frequency ridge in a nonstationary record | Re-teaching FFT; wavelet scales; interpreting overlap as new independent temporal resolution |
| 8 | Choose a multiscale view when brief events and slower components coexist | One selected CWT wavelet; scale; scale-frequency conversion supplied by implementation and sampling period; coefficient magnitude/power convention | W6–7 time-frequency reading | Compare CWT and a previously supplied STFT for short vibration impacts | DWT/filter-bank derivation; reconstruction; threshold denoising; exhaustive wavelet-family selection; treating coefficients as a calibrated PSD |
| 9 | Select FIR specifications when finite impulse response and controlled phase/delay matter | Filter specifications; impulse/frequency response; causal linear-phase FIR; group delay (L−1)/(2f_s) for appropriate symmetric FIR; pass/stop bands and transition | W5 convolution and W6 spectra; supports W14 | Remove an unwanted spectral region while preserving timing of a measured event | Repeating smoothing statistics; lengthy window-design derivation; IIR design |
| 10 | Select an efficient IIR and evaluate stability, numerical implementation and phase effects | Recursive filtering; poles inside unit circle for causal rational BIBO-stable filters after accounting for cancellations/realisation caveats; SOS representation; magnitude and phase; forward-backward offline filtering changes effective response | W5 and W9 filter vocabulary; W6 spectrum | Meet a comparable filtering requirement with an IIR and compare order, distortion and settling | Re-teaching passband/stopband; z-transform proofs; claiming same delay advantages as linear-phase FIR; presenting zero-phase processing as real-time |
| 11 | Estimate a defensible relative delay and assess whether association supports the physical question | Explicit correlation convention r_xy[k]=Σ_n x[n]y[n−k]; lag sign verified with known shift; delay of y relative to x is −k_peak/f_s for correlate(x,y); overlap and normalisation | W2 timing; W4 mean/removing offset; W6 periodic ambiguity | Estimate propagation delay between two synchronised sensor records | Trend/seasonality analysis; causal diagnosis; elaborate coherence or transfer-function estimation |
| 12 | Separate slow evolution from residual variation and handle dependence and timestamps | Timestamp quality; missingness and irregular sampling; descriptive trend and repeated cycles; trailing moving mean/RMS using W4; autocorrelation using W11; adjacent windows are dependent | W4 local summaries and W11 correlation; W13 reference regimes | Monitor drift and repeated operating cycles in a slow energy/process sensor record | ARIMA/ML forecasting; stationarity tests as a survey; repeating raw waveform statistics; treating low-rate energy records as waveform harmonic measurements |
| 13 | Convert measurements into a baseline-relative flag with a defensible false-alarm interpretation | Reuse RMS/crest/spectral-band features; one robust baseline indicator e.g. (f−median_ref)/MAD_ref with zero-MAD safeguard; threshold calibration; event grouping; normal-regime changes and leakage | W4 features; W6 spectra; W12 temporal context | Flag departures in a condition-monitoring feature sequence; compare with operating-state metadata | Supervised machine learning; fault classification; presenting unlabeled flags as proven faults; extensive new feature catalogues |
| 14 | Select enhancement by balancing noise suppression against preservation of useful physical information | Compare one already taught linear filter with a median filter and an unprocessed reference; residual and feature distortion; SNR only with a defensible clean/reference signal; reference-case transient error and timing change | W9–10 filters; W13 useful features and decisions; W4 metrics | Evaluate whether proposed vibration denoising suppresses impacts needed by the investigation | New filter design; DWT denoising, ICA, adaptive LMS as compulsory material; optimising visual smoothness alone |

The primary investigations above describe educational planning choices, not verified datasets or proof of documented deployment. Dataset and Industrial Applications reviewers must select and classify their evidence.

## Concept Ownership Matrix

I = first explicit instruction; R = retrieval/reinforcement without re-explaining the entire concept; A = a new decision or application demanding the prior concept.

| Concept | Introduced | Reinforced | Advanced application within this course | Boundary rule |
|---|---|---|---|---|
| Physical quantity, units, sensor metadata | W1 | All weeks | W13–14 defensibility of decisions | Metadata inspection is routine, never a new lecture each week |
| Time axis, sampling rate, Nyquist and aliasing | W2 | W3, W6–8 | W9–11 sampling-dependent design/delay | Sampling proofs and folding owned by W2 |
| Resolution, clipping, uncertainty distinction | W3 | W4, W6 | W13–14 measurement limits | No later claim that processing restores lost precision or clipping |
| Mean, RMS, dispersion, peak/crest | W4 | W5, W6 | W12 local statistics; W13 indicators; W14 fidelity | Later weeks calculate and interpret; they do not reteach definitions |
| Local window summary | W4 introductory | W7 distinction from transform windows | W12 temporal window choice; W13 flag duration | W4 one elementary example; W12 owns trend/dependence |
| LTI, impulse response and convolution | W5 | W9 | W10 recursive impulse responses; W14 distortion | No separate mathematical convolution lesson in filtering weeks |
| FFT axes, scaling, leakage and spectral estimates | W6 | W7–8 | W9–10 response checks; W13 band feature | W6 establishes conventions used unchanged later |
| Bin spacing vs resolving ability | W6 | W7 | W8 interpretation across scales | Do not equate CWT frequencies with FFT bins |
| STFT and fixed-window tradeoff | W7 | W8 via comparison | Optional W13 feature context | W8 receives prepared STFT output instead of rebuilding it |
| CWT and scale-frequency relationship | W8 | Optional W13 | Optional enrichment only | No compulsory DWT or wavelet denoising dependency |
| Filter specification and response | W9 | W10 | W14 evaluate utility across methods | W10 starts with already agreed specifications |
| FIR phase and delay | W9 | W10 contrast | W11 preprocessing timing; W14 event fidelity | Delay correction must be declared |
| IIR recursion, stability and numerical form | W10 | W14 | W14 enhancement comparison | No proof-heavy pole analysis |
| Correlation and lag convention | W11 | W12 autocorrelation | W13 dependence/false-alarm interpretation | W12 uses an established definition |
| Trend, repeated cycles, missingness, time dependence | W12 | W13 | W14 reference adequacy | Do not introduce a separate forecasting course |
| Reference-baseline selection and anomaly flag | W13 | W14 flag preservation | W14 compare downstream consequences | Detection is a flag, diagnosis requires other evidence |
| Noise suppression vs signal fidelity | W5 qualitative | W9–10 observed | W14 explicit comparison and evaluation | This added evaluation objective makes W14 necessary |

## Seven high-risk overlap pairs

| Week A | Week B | Overlap | Is repetition justified? | Recommended change |
|---|---|---|---|---|
| 4 | 12 | Mean/RMS, moving windows and variability | Yes only when W12 analyses chronological evolution, dependence, missing timestamps and operating cycles | W4 characterises one finite record; W12 uses these as established quantities across time. Use a slow process record in W12 rather than repeat W4's waveform exercise |
| 6 | 7–8 | Frequency axes, local spectra and component interpretation | Yes when global spectrum no longer answers when something occurred | W6 owns Fourier interpretation/scaling; W7 owns fixed windows; W8 owns scale-dependent view. Provide reusable plotting/loading helpers and no repeated FFT tutorial |
| 7 | 8 | Time-frequency maps and transient localisation | Yes if the same physical investigation illustrates a method-selection tradeoff, rather than two near-identical colourful plots | W7: changing periodic component, one fixed window. W8: short impact plus slow component, one CWT wavelet; compare against supplied W7 transform. Do not claim universal superiority of either method |
| 9 | 10 | Filter specifications, frequency response and before/after traces | Yes, comparison teaches causal implementation, phase and numerical tradeoffs | Use a shared specification and optionally same record as a controlled comparison. W9 introduces vocabulary and FIR; W10 concentrates on IIR order, stability, SOS, phase and settling |
| 11 | 12 | Autocorrelation and repeated structure | Yes if W11 estimates intersensor delay and W12 uses self-correlation to inspect persistence/cycles | W11 owns formula/lag convention. W12 interprets existing autocorrelation output and explains trend-induced association; no repeat correlation coding exercise |
| 9–10 | 14 | Removing unwanted frequency content | Only if W14 evaluates distortion and task usefulness across earlier methods | Supply filter implementations. Students select parameters and evaluate preserved transients and features. Do not introduce another low-pass design exercise |
| 13 | 14 | Features and noisy event detection | Yes if W13 defines an indicator and W14 tests whether enhancement changes useful evidence or false flags | Keep W13's baseline and criteria fixed during a W14 comparison; do not tune both denoiser and detection threshold on the same evaluation record |

## Missing foundations to embed, without adding weeks

1. **Basic complex-number interpretation:** W6 needs an accessible five-minute recognition of magnitude and phase of Fourier coefficients. Do not assume advanced complex analysis; no Euler derivation is required. W1 or course prework should diagnose the gap.
2. **Minimal Python operational readiness:** brief pre-course check for array indexing, vector operations, plotting and functions. DSP should not become a programming remediation course. Supply fixed notebook templates and local data files before class.
3. **Measurement context and calibration:** W1 introduces units, sensor range, calibration status and synchronisation; W3 revisits resolution versus accuracy. Their absence would invalidate later numerical interpretations.
4. **Finite-record and boundary effects:** introduce in W4/5, then refer to the same policy in STFT, filtering and moving summaries. State whether samples are dropped, padded or marked invalid. Do not silently substitute zeros for missing measurements.
5. **Anti-alias filtering and resampling distinction:** W2 must distinguish hypothetical sampling of a continuous signal from reducing an already sampled record; simple slicing is a controlled alias demonstration, not a safe downsampling recipe.
6. **Reference and evaluation separation:** W12–13 must distinguish baseline/reference intervals from evaluation intervals and prevent information from future times entering a claimed online method.
7. **Physical reference required for stronger claims:** healthy/faulty labels, speed, load, sensor coupling and calibration must be sought where needed. A spectral peak or anomaly flag alone does not establish a machine diagnosis.
8. **Notation convention:** choose n/k for sample/lag, f in Hz, f_s in samples/s, t and τ in seconds, and use physical units for arrays and plots. Avoid using x for both amplitude and time. Explicitly distinguish RMS from AC RMS and PSD from amplitude spectrum.

## Scope decisions requiring lead endorsement

- Retain every baseline title; add a bounded subtitle to W8 (introductory CWT), W12 (temporal structure and monitoring), and W14 (enhancement with fidelity evaluation).
- Keep first exposure to PSD limited to one guided Welch comparison in W6. Treat detailed estimator theory as optional; if a timing pilot shows overload, move the derivation and estimator comparison out of assessed content while retaining the units distinction.
- Keep denoising in W14 as evaluation of previously taught methods. Teaching wavelet threshold denoising would require a separately approved change to W8 and W14.
- Use repeated data deliberately only for controlled method comparisons (W7/8 and W9/10/14). Change the question, deliverable and criteria; do not duplicate notebook activities.
- Treat any proposed forecast model, machine-learning classifier, adaptive filter, coherence method, cepstrum or Hilbert-envelope analysis as an optional extension requiring lead approval, not automatic scope growth.

## Integration acceptance gates for Phase 2 proposals

Each weekly developer must name its primary student decision, list what it retrieves rather than teaches, keep a single primary investigation, identify at most two or three primary CLOs, and submit an exact 120-minute allocation including student execution and interpretation. Each equation must be assigned essential/supporting/optional status. All dataset claims remain candidate status until Agent E records access and provenance, and all notebook readiness claims await independent execution by Agent F.

Review result: **Phase 1 mapping is suitable for lead approval with the scope restrictions above.** This is not a final lesson quality score and no 85% score is asserted before lesson evidence exists.
