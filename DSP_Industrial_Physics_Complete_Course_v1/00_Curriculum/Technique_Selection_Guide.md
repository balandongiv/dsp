# Choose a method from a measurement question

|Question|Start with|Critical choice|What this alone cannot establish|
|---|---|---|---|
|Can the acquisition preserve the required information?|Sampling/ADC checks(W2–3)|Bandwidth,analogueprotection,range,calibration|Post-hoc recovery ofaliases/clipping|
|How large or variable is a stable segment?|Time-domain descriptors(W4)|Offset,bandwidth,window/support|Which cause produced the amplitude|
|How will a known simple system reshape the input?|Convolution(W5)|LTIvalidity,initialstate,edges|Response of a nonlinear/changing system|
|Which frequencies occur in a steady record?|FFT/Welch(W6)|Duration,window,amplitudevsdensity|When components occurred or a fault identity|
|When does frequency content change?|STFT(W7)|Windowduration/hop,units/colourlimits|Arbitrarilyfinejointtimefrequencyresolution|
|Where are brief multiscale events?|CWT(W8)|Wavelet/frequencyband/support/edges|CalibratedPSD or confirmed impact cause|
|Can we isolate a useful band?|FIR/IIR(W9–10)|Magnitude,delay,stability,causal/offline|Recoveryoflostacquisitioninformation|
|Which signal is later?|Cross-correlation(W11)|Argument/lagconvention,clock/geometry,searchbound|Causality or propagationwithoutcontext|
|How does operation evolve over time?|Timestamped summaries(W12)|Gaps,coverage,timeordering,baseline|Forecastorlong-termdegradationfromashortrecord|
|Which records deserve inspection?|Features/baselinethreshold(W13)|Held-outfileroles,matchedconditions,zerospread|Generalisedfaultdiagnosisorpopulationrisk|
|Does processing help the physical objective?|Fidelitycomparison(W14)|Referencequality,localretention,commoninterior|That smoother necessarily means more accurate|

For an unfamiliar signal: state physical question→inspect units/acquisition/context→select one relevant representation or transformation→verify with a controlled reference→apply to measured data→interpret with limitations→request corroboration. This guide retrieves course decisions; it adds no weekly topic or compulsory class time.
