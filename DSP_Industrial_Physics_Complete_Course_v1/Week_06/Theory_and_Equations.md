# E. Mathematics and interpretation — Week 6
Use U for the actual supplied signal unit. Paderborn amplitudes are native values with calibration unverified; U must not be silently replaced with m/s². Core calculations use a nominal uniform clock and a selected approximately steady segment. Stationarity is a modelling judgement, not established by a healthy label.

## Essential: frequency axis and finite-record scale
\(f_k=kf_s/M\); with no padding M=N, \(\Delta f=f_s/N=1/T\), where \(T=N/f_s\).
Symbols: fs in Hz; N acquired samples; M FFT length including optional zeros, M≥N; integer k=0…floor(M/2); f and Δf in Hz; T is record-bin duration in s. Meaning: frequency values at which the transform is evaluated. Use to label real FFT output. Assumptions: real uniformly sampled data and known fs; acquisition must already meet W2 requirements. Do not treat Δf as a universal two-tone resolving limit: window main-lobe width, duration, amplitude ratio and noise matter. Padding increases M but not acquired T. Worked example: fs=1000, N=M=1000 gives 1 Hz spacing; k=50 gives 50 Hz. M=4000 gives 0.25 Hz plotting grid but same one-second information. Error: claiming four times better physical resolution. Students calculate/apply.

## Supporting: DFT, magnitude and phase
\(X_w[k]=\sum_{n=0}^{N-1} w[n]x[n]e^{-i2\pi kn/M}\).
Symbols: x[n] in U; w[n] dimensionless chosen window; Xw in U times dimensionless sample sum; n sample index, k frequency index; i²=−1; M FFT length. Meaning: compare finite data with oscillatory patterns; FFT computes this DFT efficiently. Magnitude of a+ib is \(\sqrt{a^2+b^2}\), phase is \(\operatorname{atan2}(b,a)\) rad. Here a and b are respectively the real and imaginary components, in the same transform-sum units as Xw; atan2 gives their angle with quadrant retained. These describe size and angular alignment, not a new measured quantity. Example 3+4i has magnitude 5 and phase about 0.927 rad. Phase depends on time origin and is unreliable where magnitude is negligible. No phase diagnostic or derivation is assessed. Use this expression to recognise operation; do not treat an FFT as proof of cause or stationarity.

A finite record implicitly restricts observation to a window. A rectangular crop can distribute an off-grid tone across many bins (leakage). A Hann window tapers endpoints, reducing distant sidelobes while broadening the central peak. It does not remove all leakage or make true frequencies land exactly on bins. Only Hann and rectangular contrast are needed; formula for Hann is not assessed.

## Essential: one-sided peak-amplitude convention
\(A[k]=d_k|X_w[k]|/|\sum_nw[n]|\).
For even M: dk=1 at k=0 and k=M/2, otherwise 2. For odd M: dk=1 only at DC, 2 for all positive bins. Symbols: A in U; dk dimensionless one-sided factor; sum(w) is coherent-gain denominator. Assumptions: real input, nonzero window sum; comparison of sinusoidal amplitude is most accurate for isolated bin-centred components sufficiently away from DC/Nyquist. Use to report a known isolated tone’s **peak**, not RMS, amplitude. Off-bin sampled peak can underestimate true amplitude (scalloping), and nearby tones interfere; sum-window correction alone does not solve this. Do not use amplitude-spectrum peaks as broadband power or PSD.
Worked example: N=1000, rectangular w=1, x=2 sin(2π50n/1000) V gives |X[50]|=1000 V and A[50]=2 V peak. Constant 3 V yields A[0]=3 V, not 6 V. Even-length alternating ±2 V gives Nyquist A=2 V, not 4. For an isolated sinusoid only, RMS=peak/√2 from W4. Error: doubling every real-FFT bin or using N for Hann denominator instead of sum(w). Students apply supplied scaling and explain endpoints; no transform derivation.

## Supporting: density estimate and Welch average
For one segment, \(P_j[k]=d_k|X_{w,j}[k]|^2/(f_s\sum_nw[n]^2)\). Welch averages the modified segment periodograms: \(\widehat P[k]=(1/J)\sum_{j=1}^{J}P_j[k]\).
Symbols: j segment index; J number of segments; all other symbols as above, but N now segment length; P in U²/Hz. Detrending is done per segment in supplied Welch call. Meaning: estimate how mean-square variation is distributed over frequency, averaging segments to reduce variability. Use for a roughly stationary broadband description, with stated segment duration, overlap and window. Segmentation shortens duration and broadens resolving scale; overlapping segments are not independent observations. No universal variance guarantee is asserted for this particular finite record.
Worked example: fs=1000, 1000-point segment gives 1 Hz grid; a pure bin-centred 2 V-peak sinusoid has total mean-square 2 V². Hann redistributes density across adjacent bins; a density height alone is not a 2 V amplitude. For a suitably resolved estimate, \(\sum_k P[k]\Delta f\) approximates mean-square of the detrended signal, units U². This is signal mean square, not mechanical energy without a further physical model. Do not sum peak-amplitude bins as power; do not call native-unit power density a calibrated acceleration PSD.
Student expectation: interpret normalisation/units and use a library implementation. Squared-window normalisation is supplied, not derived. Advanced confidence intervals, equivalent noise bandwidth derivations and alternative estimators are optional lecturer background, not core.

## Application assumptions and limitations
Whole-record spectra discard event timing; changing speed may smear components. A peak could be rotation-related, resonance, electrical interference or other mechanisms. Need speed, geometry, load, mounting, calibration and independent fault evidence to identify a cause. Aliasing cannot be undone here. Frequency accuracy is limited by clock accuracy; output decimals are not uncertainty estimates.

## Primary technical references checked
- https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html — real FFT endpoints and symmetry.
- https://numpy.org/doc/stable/reference/generated/numpy.fft.rfftfreq.html — real FFT frequency values.
- https://docs.scipy.org/doc/scipy/tutorial/signal.html#spectral-analysis — amplitude/density window normalisations and leakage.
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html — segment averaging, detrending, overlap and density units.
