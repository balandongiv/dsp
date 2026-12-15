# E. Theory and equations
## Essential 1 — Time grid and record length
\(T_s=1/f_s,\ t_n=nT_s\), where fs is uniform sampling rate in samples/s (Hz), Ts interval in seconds, n dimensionless integer, tn seconds relative to start. For N samples indexed 0…N−1, first-to-last span is (N−1)/fs. A half-open acquisition interval of duration T=N/fs contains N samples when N is integer. These are different duration conventions.

Physical meaning: the clock assigns the time axis, not the amplitude calibration. Assumptions: uniform, known clock; negligible timing jitter for this exercise. Use for uniformly sampled arrays; do not apply a single fs to irregular timestamps without checking. Example: fs=1000 Hz, Ts=0.001 s; N=2000 samples represents [0,2) s, last timestamp 1.999 s. Error: linspace(0,2,2000) includes both endpoints and gives a different rate. Students calculate and apply.

## Essential 2 — Sampling condition and Nyquist frequency
\(f_N=f_s/2;\quad f_s>2B\). fN is Nyquist frequency (Hz); B highest nonzero analogue frequency in the ideal low-pass band-limited input (Hz). Signal amplitude may have any calibrated unit U. Assumptions: uniform exact timing, ideal band limitation, sufficient observation/reconstruction model; theorem concerns recoverability, not sensor accuracy or guaranteed finite-record resolution. Noise and interference count as input content too. This course treats baseband low-pass sampling; specialised bandpass sampling is excluded.

Use as the ideal lower-rate bound before considering filter transition, attenuation, clock and instrumentation. Do not take the requested analysis band alone as proof of the input bandwidth. A 400 Hz desired band suggests fs>800 Hz, but 800 Hz fails the strict bound and 1000 Hz leaves only 100 Hz from B to Nyquist for a conservative filter transition. Choosing 5000 Hz leaves 2100 Hz to Nyquist, but analogue attenuation above 2500 Hz and protection of the instrument remain necessary. No universal “10×” rule is taught. Error: a highest-frequency sine sampled at exactly twice its frequency can be all zeros for an unfortunate phase. Students explain and select.

## Essential 3 — Real-tone alias magnitude
\(f_a=|((f+f_s/2)\bmod f_s)-f_s/2|\). f is nonnegative input tone frequency in Hz; fs sampling rate Hz; fa alias magnitude in [0,fs/2] Hz; mod folds into one sampling interval. Equivalent: choose integer k so |f−kfs| lies in [0,fs/2]. The formula reports magnitude, not alias phase or direction. Use for one real sinusoid under uniform sampling; do not infer a unique original frequency from fa or apply a single-tone formula to interpret an entire broadband waveform. Multiple components may fold together.

Worked example: f=180 Hz, fs=200 Hz, k=1 → fa=20 Hz. A cosine with phase zero gives \(x[n]=A\cos(2\pi f n/f_s)\); A peak amplitude in U, n sample index, argument radians, f/fs cycles/sample. Here cos(2π·180n/200)=cos(2π·20n/200). This equality depends on using cosine/equivalent phase; a sine may reverse sign. The loss is non-uniqueness, not random numerical error. Students calculate and interpret; derivation of a sampling spectrum is not required.

## Supporting — Consecutive rate reduction
Keeping every Mth sample gives \(f_{s,new}=f_{s,old}/M\), M positive integer, rates in Hz. Requires a suitable low-pass stage BEFORE discarding samples to avoid NEW aliasing. Digital prefiltering is possible here only because a higher-rate digital record already exists. It cannot undo aliasing that happened at the original ADC. Example: original fs=8000 Hz, M=8 → new fs=1000 Hz; preserve only a suitable band below 500 Hz after allowing a transition. This is a supplied processing operation, not filter design. Boundaries and passband loss matter; do not compare edge samples as if filtering had infinite context. Students recognise and interpret.

## Physical anti-aliasing requirements
Specify passband of interest, maximum allowable in-band error, likely out-of-band levels, available transition and required rejection; use the actual acquisition response. A simple conservative choice attenuates content before Nyquist. Less conservative passband-protection specifications require the instrument's full folding analysis; excluded here. Analogue pre-ADC protection may include the ADC's internal oversampling/filter architecture; a user's software filter after acquisition is different. A sensor's natural bandwidth must be evidenced before treating it as adequate protection.

No advanced equations are assessed. Optional enrichment: sampling comb/reconstruction proofs belong outside the 120-minute core.

## Primary technical sources checked 15 October 2026
- NI, [Acquiring an Analog Signal](https://www.ni.com/en/shop/data-acquisition/measurement-fundamentals/analog-fundamentals/acquiring-an-analog-signal--bandwidth--nyquist-sampling-theorem-.html): acquisition bandwidth and anti-aliasing location.
- NI, [Anti-Aliasing Filters and Their Usage Explained](https://www.ni.com/en/shop/data-acquisition/measurement-fundamentals/analog-fundamentals/anti-aliasing-filters-and-their-usage-explained.html): practical filter transition versus ideal bound. These establish instrumentation principles, not a universal required sample-rate multiple.
- SciPy, [resample_poly](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html): supplied rate-change operation uses low-pass FIR filtering before downsampling; default boundary extension is zero. Notebook explicitly uses line padding and excludes edges in comparison. Actual installed version recorded in author execution.
