# Concept ownership — v0.1, proposed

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
