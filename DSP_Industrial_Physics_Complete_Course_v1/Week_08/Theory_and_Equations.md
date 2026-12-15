# E. Theory and equations
## Essential: samples and pseudo-frequency
\(T_s=1/f_s,\qquad f(a)=f_\psi/(aT_s)\).
Ts is sample period in s, fs rate in Hz, a positive dimensionless scale, fψ the wavelet's normalised centre-frequency parameter under the library convention (cycles per sample at scale 1), f(a) in Hz. For cmor1.5-1.0 the numerical centre is approximately 1; use the library, not a hard-coded universal constant. At fs=2000 Hz, a=20 gives 100 Hz, a=10 gives 200 Hz. Use to label/choose a scale grid; not to infer absolute Fourier frequencies for every short burst or another wavelet using the same constant. Frequency is wavelet-dependent pseudo-frequency, not a promise of exact stationary Fourier-bin identification.

Code: `scales=pywt.frequency2scale(wavelet, target_hz/fs)` then `pywt.scale2frequency(wavelet, scales)*fs`; `pywt.cwt(..., sampling_period=1/fs)` returns the equivalent Hz array. **frequency2scale takes frequency normalised by fs, not by Nyquist.** All scales here are >=5 in controlled examples and >=8 in measured examples. Very small scales can undersample the analysing wavelet and alias even below a nominal Nyquist interpretation; inspect wavelet response when extending this grid. Avoid scale=1 teaching examples.

## Supporting: what the CWT measures
For explanatory discrete convention, \(C(a,b)=a^{-1/2}\sum_n x[n]\psi^*((n-b)/a)\).
x[n] is sampled amplitude in native U, n sample index, b analysis location in sample units, ψ dimensionless complex wavelet, star complex conjugation, C complex coefficient in the chosen discrete normalisation. Use the expression only to recognise sliding similarity and scale normalisation; do not derive or implement it. PyWavelets computes its own documented discretisation via integrated wavelets; exact coefficients depend on implementation, sampling and scale. The plot shows |C| labelled **coefficient magnitude (native amplitude, library normalisation)**, not calibrated PSD U²/Hz or physical energy. A larger coefficient can indicate stronger matched activity but magnitudes across scales and transforms are not interchangeable amplitude measurements.

Worked interpretation: if two coefficients under identical scale/implementation are 0.2 and 0.4, the second has twice coefficient magnitude, not necessarily twice calibrated vibration power. Do not compare 0.4 CWT colour units directly with 0.4 STFT amplitude or PSD. Squaring coefficients changes display convention, not automatically a calibrated PSD.

## Essential: boundary exclusion
\(m(a)=\lceil 8a\rceil,\quad \tau(a)=m(a)/f_s\).
m is conservative margin in samples; τ seconds. This teaching rule uses the default ±8 dimensionless support of the chosen wavelet implementation; it is deliberately conservative and **not a formal statistical cone of influence**. Samples less than m from either edge are boundary-sensitive. For a=20, fs=2000, margin=160 samples=80 ms per side. For measured fs64000 and largest scale64, common margin=512 samples=8 ms. If the remaining interval vanishes, acquire/use a longer record or narrow the target band; do not pretend trustworthy low frequencies exist. Use one common largest-scale margin in plots for easy first reading; advanced scale-specific masks are optional enrichment.

## Controlled model — supporting only
\(x(t)=\sin(2\pi100t)+2e^{-((t-0.55)/0.012)^2}\sin(2\pi300t)\).
t in s; x dimensionless authored reference; frequencies Hz, envelope width 0.012 s, centre 0.55 s. This is a known 100 Hz component plus constructed local 300 Hz burst. Use to verify software localisation; not to claim that a measured bearing burst has this physical origin. At centre, envelope=1 and high-frequency burst amplitude=2. Endpoint and finite-wavelet responses smear extent, so no promise of a sharply bounded event.

## Scope and sources
Essential mathematics is selecting/reading frequency and time, not derivations. Advanced optional enrichment: scale-specific support masks and statistically calibrated significance; neither tested nor required. No DWT or denoising.
- PyWavelets official CWT documentation: https://pywavelets.readthedocs.io/en/latest/ref/cwt.html — scale conversions, complex Morlet, scale undersampling and default support. Source checked during authoring; exact version recorded after execution.
- Original dataset publication/rate documentation: https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf — measured test-rig context, not proof of our local event labels.
