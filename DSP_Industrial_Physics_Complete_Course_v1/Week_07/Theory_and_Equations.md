# E. Essential and supporting mathematics
## Essential: fixed-window STFT as repeated established FFT analysis
\(X[m,k]=\sum_{n=0}^{L-1}x[n+mH]w[n]\exp(-j2\pi kn/L)\).
Here x is a real uniformly sampled signal in unit U; n local sample index, m frame index, k frequency-bin index, L window samples, H hop samples, w dimensionless Hann window, j²=−1 and X has U times the dimensionless summation convention. This is a supporting recognition equation: students explain windowing and frame index, not derive complex-transform identities. Local variation is represented by changing columns; the window does not make a rapidly changing signal truly stationary.

Use when one fixed temporal/frequency compromise answers the question. Do not apply ordinary uniform-grid STFT to irregular timestamps without resolving sampling assumptions; do not read a column as an instantaneous point. Example L=256,H=128 starts frames at0,128,256 samples: each contains256 samples. Common error: confusing frame m with original sample n or calling the magnitude a PSD without normalisation.

## Essential: parameter choices
\(T_w=L/f_s,\quad T_h=H/f_s,\quad q=1-H/L,\quad\Delta f=f_s/N_{FFT}\).
fs samples/s (Hz), Tw seconds of window support, Th seconds between columns, q overlap fraction (dimensionless), NFFT transform length samples, df bin spacing Hz. Core uses NFFT=L. Uniform timing, integer0<H≤L and NFFT≥L assumed. Use to select duration and display density. Do not equate df with guaranteed resolution: actual resolving ability depends on Hann mainlobe, SNR, separation and stationarity; zero padding samples the same windowed transform more densely. Overlap changes output sampling and dependence, not the fixed window's information support.

At16kHz: L256,H128 gives Tw16ms,Th8ms,q0.5,df62.5Hz. L2048,H1024 gives Tw128ms,Th64ms,df7.8125Hz. Narrower frequency grid comes with a longer averaging support. Neither produces guaranteed16/128ms event-time accuracy. Students calculate and select; no uncertainty-product proof.

## Supporting: centre time and boundaries
\(t_m=(mH+L/2)/f_s\) is the library's conventional centre label for full segments starting at sample mH. t in seconds, other symbols as above. A frame at0.5s with Tw0.128s summarises approximately0.436–0.564s, not a point event at exactly0.5s. Only full windows are retained; no zero padding at record ends. Use support ranges for interpretation and missing-edge qualification. Do not claim events outside first/last centre are absent. Students recognise; half-sample conventions need no separate derivation.

## Essential interpretation / supporting normalisation: density colour
\(P[m,k]=c_k|X[m,k]|^2/(f_s\sum_n w[n]^2)\), for real one-sided spectra, c=2 for interior positive-frequency bins and1 at DC and Nyquist when present. P units U²/Hz. Assumes the declared DFT/window convention, no detrending in notebook, real input and one-sided density. This is supplied by SciPy, not manually programmed by students. Use for local mean-square spectral density, not peak amplitude. Integrating P across frequency estimates local window-weighted mean square. Example local density1e−4U²/Hz over a10Hz band contributes approximately1e−3U² if effectively flat; do not take sqrt(P) as a tone's peak amplitude. Students interpret, not derive.

\(D=10\log_{10}(P/P_{ref})\). D in dB relative to a specified density, Pref=1 FS²/Hz here: FS denotes the normalised digital-full-scale amplitude convention, not pressure. Ratio is dimensionless. Code floors P at1e−12FS²/Hz solely to avoid log zero; colours below floor are clipped. P1=1e−4→−40dB; P2=1e−6→−60dB,20dB density difference, not20Pa. Same limits−100…−60dB are used for both windows. Display saturation is stated; brightness differences across resolutions can reflect changed density concentration, not changed total physical power. No dB SPL or calibrated acoustic-intensity interpretation.

## Advanced optional (not taught or assessed)
STFT inversion, overlap-add reconstruction, reassignment and time-frequency uncertainty proofs. CWT belongs to W8, not this class.

## Checked primary sources
- [SciPy spectrogram documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.spectrogram.html), inspected15 October2026: one-sided density units and full-window behaviour. This API is designated legacy; it remains available in tested SciPy1.17.0 and is selected for a compact scaffold. A future migration to ShortTimeFFT must reproduce scaling/time conventions and pass reference checks before teaching; no unsupported removal claim.
- [MIMII producer release](https://zenodo.org/records/3384388), Purohit et al.(2019), Hitachi: measured machine and factory background sounds, microphone-array acquisition, licence and research context. The release supports dataset provenance, not a universal fault-diagnosis claim.
