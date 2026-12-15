# E. Mathematics, assumptions and use
Notation: x[n],y[n] have unit U; n,k sample indices; fs=64000 Hz; f is Hz; ω=2πf/fs is rad/sample; coefficients are dimensionless for this same-unit digital stage. Students apply supplied library operations and interpret equations, without transform derivations.

## Essential: recursive section
For a normalized second-order section,
**y[n]=b0 x[n]+b1 x[n−1]+b2 x[n−2]−a1 y[n−1]−a2 y[n−2].** b0,b1,b2 are feedforward and a1,a2 feedback coefficients; a0=1 after normalization. All terms have unit U. Use for a causal, fixed LTI section with declared initial state; not for nonlinear/clipped sensing or changing coefficients without qualification. Example x[0]=1 V, x[n]=0 V for all n≠0 (a unit-amplitude impulse), prior inputs/outputs zero, b0=0.2,b1=0.1,b2=0,a1=−0.5,a2=0 gives y[0]=0.2 V and y[1]=0.1+0.5×0.2=0.2 V. This numerical section illustrates recursion, not the full class design. Common error: adding a1 feedback because one forgot the displayed minus sign. Actual class code uses SOS library implementation instead of coding this recurrence.

An IIR impulse response can continue indefinitely while decaying; infinite duration does not mean unbounded amplitude or infinite stored history. A finite number of states updates the output. SOS cascades small sections rather than combining a high-degree polynomial; this reduces numerical sensitivity, not a guarantee against all overflow or bad coefficients.

## Essential: amplitude ratio in decibels
**G(f)=20log10(|H(f)|)** dB. H is output/input amplitude ratio for sinusoidal steady state, dimensionless. Use amplitude ratios; not dimensional amplitudes alone or a power ratio without changing the coefficient. At |H|=0.01, G=−40 dB; at 1 dB loss, |H|=10^(−1/20)≈0.89125. A loss/attenuation is reported positive: Lp=−min(passband G), As=−max(stopband G) for this normalized lowpass. Passband includes DC and 2000 Hz; stopband begins at 5000 Hz. Use a sufficiently dense grid plus exact edges; a sampled grid is a numerical check, not a mathematical proof for every arbitrary filter.

## Supporting: supplied transfer model and poles
**H(z)=K ∏(z−zi)/∏(z−pi)**; z is a dimensionless complex evaluation variable, K gain, zi zeros and pi poles. Recognise this representation only; no z-transform calculation is required. Pole radii **|pi|<1** imply causal rational BIBO stability for the stated minimal realization after exact cancellations are accounted for. BIBO means bounded input produces bounded output in exact arithmetic, with stable zero-input modes; roundoff/overflow and implementation still require checks. Example pole 0.9 has |p|=0.9 and decays; 1.01 grows. Avoid inferring physical stability of the machine from digital filter poles. Pole locations are read from the actual designed coefficients using `sos2zpk`, not assumed because “Butterworth is stable.”

## Essential: sample rate and cutoff conventions
**ω=2πf/fs** converts Hz to rad/sample; f,fs both Hz. At f=2000,fs=64000, ω=π/16≈0.19635 rad/sample. Use fs in both buttord and butter so frequencies remain Hz. Without fs, normalized frequency conventions differ. Never pass a Hz cutoff to a normalized-frequency API.

SciPy Butterworth Wn is the half-power cutoff (about −3.0103 dB), not the 1 dB pass edge. With wp=2000,ws=5000,gpass=1,gstop=40,fs=64000, actual design gives order 6, Wn≈2236.561 Hz, three SOS. This cutoff is a library design output; students need not derive the order formula.

## Supporting: phase and group delay
**τg(f)=−dφ/dω /fs**, seconds; φ is unwrapped phase in radians, ω rad/sample. Use in a region of nonzero response with smooth phase. Numerical gradient is a supplied diagnostic, not a proof of the delay of arbitrary transient peaks. Around passband the class IIR varies approximately 0.274–0.455 ms. W9 symmetric 101-tap FIR delay is **τFIR=(101−1)/(2fs)=0.78125 ms**, retrieved without rederiving FIR design. A smaller mean delay does not imply less waveform distortion: components at different frequencies shift differently. Do not interpret group delay in deep stopband or at a response zero. A 2 ms passband group-delay budget is met here, but separately examine settling, onset and event peak distortion for the physical task.

## Supporting caution: forward–backward offline processing
For a real-coefficient filter with adequate interior record support, forward then reverse filtering gives effective **Heff(e^jω)=H(e^jω)H(e^−jω)=|H(e^jω)|²**. H is dimensionless and ω rad/sample. Phase cancels in ideal interior steady state; magnitude response is squared, so one-pass −1 dB becomes about −2 dB and −40 dB about −80 dB. Edges depend on padding/state assumptions. It requires future data and is unavailable for immediate control; it is not the same magnitude design with free zero delay. This is an optional interpretation caution, no second compulsory demo.

Advanced exclusions: bilinear transform, pole-placement algebra, prototype derivations and IIR-family surveys. Equations above are for interpretation/application; no lengthy proofs.

Primary documentation: [buttord](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.buttord.html), [butter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html), [sosfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html), [sosfiltfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html). Sources support API, representation and processing behavior, not a claim about a named industrial deployment.
