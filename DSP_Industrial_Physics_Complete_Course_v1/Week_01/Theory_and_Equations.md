# E. Theory and equations — Week 1

## Essential vocabulary and workflow
A **signal** is a quantity varying over an independent variable, usually time here. The **measurand** is the physical quantity intended to be measured. A **transducer** converts a physical input to an electrical output; **conditioning** adjusts or protects that output before acquisition. **Acquisition** records samples; the analogue input is continuous in time while stored digital values are discrete in time and amplitude. **Metadata** describe how numbers were obtained. **DSP** operates on those stored values. The processing objective follows the physical question, rather than choosing an impressive algorithm first.

A digital trace can contain useful physical variation, environmental interference, instrument effects and faults. Variation is not automatically noise. This week performs inspection, not decomposition. A line joining samples is a display convention, not evidence of values between samples. Relative digital amplitude is not a calibrated physical unit. A microphone chain and an accelerometer chain measure different quantities even if both produce similar oscillatory plots.

## Essential: sampling interval and time axis
\(T_s=1/f_s\), \(t[n]=t_0+n/f_s\), for \(n=0,\ldots,N-1\).
- Symbols: n is dimensionless integer index; N is sample count; fs is sample rate in samples/s (Hz); Ts and t are seconds; t0 is the start time in seconds relative to the chosen origin.
- Physical meaning: assign a time to each uniformly spaced recorded value. Here set t0=0 for elapsed time, not a calendar timestamp.
- Assumptions: one uniform clock, known rate and no missing samples within the selected array. This equation does not establish that sampling was sufficiently fast.
- Use: labelled time plots and selecting a time interval. Do not use blindly for dropped samples or irregular timestamped records; inspect actual timestamps in those cases (Week 12).
- Worked number: N=6 and fs=1000 Hz gives Ts=0.001 s and times [0,0.001,0.002,0.003,0.004,0.005] s. The fifth indexed value x[4] occurs at 0.004 s.
- Common error: interpreting `np.arange(N)` as seconds without division by fs; using `linspace(0,N/fs,N)` shifts all but the first time.
- Student expectation: calculate and apply; no derivation.

## Supporting: duration conventions
\(T_{span}=(N-1)/f_s\); \(T_{bins}=N/f_s\).
- Symbols: Tspan is the interval between first and last sample times; Tbins is the duration represented by N sampling bins under a sample-and-hold/bin convention. Units: seconds.
- Meaning/assumptions: both describe a uniformly sampled finite record under explicitly different endpoint conventions. Neither claims the exact physical event duration or acquisition startup history.
- Use: report which convention is meant. Avoid interchanging them for very short records. For N=6, fs=1000 Hz, Tspan=0.005 s while Tbins=0.006 s. A crop `[0:6]` includes six values and excludes index 6.
- Error: calling the difference a clock fault. Student expectation: recognise and interpret; use the first/last times for plot limits.

## Supporting: calibration as a conditional measurement model
\(q[n]=(v[n]-v_0)/S\).
- Symbols: q is the inferred physical quantity in U; v is recorded voltage in V; v0 is offset in V; S is sensitivity in V/U. Example U=m/s² only for a calibrated accelerometer, not audio samples.
- Meaning: convert electrical output through a known linear calibration. Assumptions: linear sensitivity applicable to frequency, range, mounting and environmental conditions; no clipping; offset appropriate to acquisition; calibration uncertainty retained.
- Use: only when the instrument supplies traceable applicable calibration. Do not use for unknown microphone full-scale values, saturated channels or an arbitrary dataset scaling.
- Worked number: v=0.25 V, v0=0.05 V, S=0.10 V/(m/s²) gives q=2.0 m/s². This calculation does not imply zero uncertainty or adequate dynamic bandwidth.
- Error: inferring instrument accuracy from the number of decimal places. Student expectation: interpret and perform one supplied calculation, not design a calibration experiment.

## Not core this week
Sampling theorem and aliasing (W2), ADC-step equations (W3), RMS/variance (W4), convolution (W5), FFT/PSD (W6). No advanced mathematics is compulsory. Technical metadata must be supplied before an engineering judgement: sensor position, measured quantity, units/calibration, sampling clock, record duration, conditioning, speed/load, environmental conditions, reference state and recording transformations.

## Primary sources used
- NumPy `arange`: https://numpy.org/doc/stable/reference/generated/numpy.arange.html — supports integer sample-index construction; no physical sampling claim is attributed to software documentation.
- NIST metrological traceability policy: https://www.nist.gov/calibrations/traceability — calibration traceability does not by itself establish fitness for a particular measurement need; uncertainty matters.
- NIST measurement-system characterisation: https://www.nist.gov/publications/traceability-considerations-characterization-and-use-measuring-systems-0 — supports separating measurement values from uncertainty and system characterisation.
Dataset-specific acquisition claims belong to the shared producer provenance record, not these generic equations.
