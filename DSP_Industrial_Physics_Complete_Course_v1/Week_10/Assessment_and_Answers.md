# H. Assessment bank — 30 marks
Seven questions support CLO2,3,4; theory explanation reinforces CLO1 without claiming a fourth primary CLO. Only short selected questions belong in the five-minute exit check; remaining bank supports discussion/portfolio without an extra compulsory lab. Types distinguish conceptual, quantitative, practical and evaluative evidence.

### Q1 Conceptual/evaluative, CLO2, 3 marks
An implementation offers a single high-degree polynomial or a cascade of second-order sections for the same IIR. Which is preferable here and what does the choice fail to guarantee?
Answer: SOS (1), reduced numerical sensitivity (1), not a guarantee against overflow, bad coefficients, distortion or physical measurement error (1). No claim that library name itself proves stability.

### Q2 Conceptual, CLO4, 3 marks
A filter has all implemented pole radii below one. Does this establish machine stability or undistorted event timing?
Answer: causal rational digital-filter BIBO stability under stated realization/arithmetic assumptions (1); not mechanical machine stability (1); phase/transient distortion may persist (1).

### Q3 Conceptual/quantitative, CLO2, 3 marks
Pass loss is ≤1 dB and stop attenuation ≥40 dB. Translate those into amplitude ratios and explain why a Butterworth cutoff cannot simply be set equal to the 1 dB pass edge.
Answer: minimum pass ratio ≈0.89125 (1); maximum stop ratio 0.01 (1); cutoff is half-power/~−3.01 dB, so order-selection output Wn differs from wp (1).

### Q4 Response-table interpretation, CLO4, 5 marks
Measured numerical stimulus from baseline design (rounded):

| Design | Pass loss (dB) | Stop attenuation (dB) | Passband delay (ms) |
|---|---:|---:|---:|
| Butterworth order 6 SOS |1.00|42.78|0.274–0.455|
| Provided 101-tap symmetric FIR |<1|>40|0.78125 constant|

Both satisfy the stated magnitude and ≤2 ms group-delay targets. Does the IIR dominate the FIR? Explain with one further check needed.
Answer: both pass stated checks (1); IIR delay is smaller in this band (1); varies with frequency unlike FIR (1); no universal dominance because waveform shape/numerical/resource tradeoffs differ (1); check transient distortion/settling or target hardware cost (1). No exact FIR magnitude figures are assumed beyond measured specification check.

### Q5 Processed-result interpretation, CLO4, 4 marks
One pass has G(2kHz)=−1 dB and G(5kHz)=−42.78 dB. An offline forward–backward version gives near-interior effective gain −2 and −85.56 dB. A report says “same filter, zero latency, suitable for immediate safety control.” Evaluate.
Answer: magnitude squared doubles dB loss/attenuation (1); phase cancellation applies to interior/offline assumptions (1); future samples needed, so no immediate causal operation (1); edge-state/padding artifacts and revised pass specification must be checked (1).

### Q6 Industrial scenario selection/evaluation, CLO2, 6 marks
A physicist is asked to suppress ≥5 kHz in a 64 kHz bearing measurement while preserving ≤2 kHz and causal timing below 2 ms. An engineer wants lower computation, another wants waveform timing preserved. Recommend a provisional choice and state limitations.
Rubric: check magnitude requirements numerically (1); use SOS IIR as compact candidate rather than assume polynomial robustness (1); compare with provided FIR when constant timing/shape matters (1); distinguish frequency-dependent delay from transient latency and request event tolerance (1); retain raw data and seek calibration/band justification (1); no fault diagnosis or target-device benchmark inferred from one research trace (1). Either provisional choice earns full marks if defended against the actual constraints.

### Q7 Python-based practical interpretation, CLO3, 6 marks
Run supplied `buttord` then `butter(...,output='sos',fs=64000)`. Obtain order, cutoff, pole radius and pass/stop gain from real coefficients. A classmate checks only `np.isfinite(output)`. Repair the verification.
Model operations:
```python
N,Wn=signal.buttord(2000,5000,1,40,fs=64000)
sos=signal.butter(N,Wn,fs=64000,output='sos')
_,p,_=signal.sos2zpk(sos)
assert np.max(abs(p))<1
f=np.unique(np.r_[np.linspace(0,32000,65537),2000,5000])
f,H=signal.sosfreqz(sos,worN=f,fs=64000)
g=20*np.log10(np.maximum(abs(H),1e-15))
assert g[f<=2000].min()>=-1.00001
assert g[f>=5000].max()<=-40
```
Rubric: rate consistent in both APIs (1); actual order/cutoff reported ~6/2236.56Hz (1); actual pole check (1); response grid with exact boundaries (1); pass/stop assertions (1); finite output alone does not verify magnitude, stability or physical fidelity (1). Equivalent code accepted; no function-name memorization marks.
