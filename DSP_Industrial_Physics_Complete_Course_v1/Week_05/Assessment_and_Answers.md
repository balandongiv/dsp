# H. Assessment, stimuli and marking guide
Seven questions, 30 marks total. These are a bank for formative/portfolio use, not seven compulsory tasks during the five-minute exit check. Use Q1, Q2 and one clause of Q5 for that check. The full bank does not create an additional lab requirement. Primary CLOs: 1,3,4; scenario selection reinforces CLO2 but is assessed here mainly as physical interpretation (CLO4).

## Q1 — Conceptual, CLO1, 3 marks
What is the response h[n] of the specified three-tap average to a discrete unit impulse, and what two system properties let it predict other inputs?
**Answer/rubric:** [1/3,1/3,1/3] at n=0,1,2 (1); linearity (1); time invariance with zero initial state (1). Do not accept “all sensors have this response.”

## Q2 — Conceptual, CLO1, 3 marks
A recorder clips at ±1 V. Compare its response to 0.8 V and 1.6 V. Explain whether the same LTI convolution model describes this entire amplitude range.
**Answer:** 0.8 and 1 V outputs (1); doubling the first would give 1.6 V, inconsistent with 1 V (1); linearity fails over this range, so a fixed LTI model is unsuitable (1). A limited unsaturated approximation is permissible if explicitly qualified.

## Q3 — Conceptual/calculation, CLO1, 3 marks
A 100-sample record at 1000 Hz is processed by a causal three-tap average. State full/valid lengths and the timestamp of the first valid output.
**Answer:** 102 full (1), 98 valid (1), endpoint n=2 or 0.002 s (1). Center-label 0.001 s can be discussed as a deliberate offline alignment convention but does not answer the stated causal-endpoint question.

## Q4 — Result interpretation, CLO4, 5 marks
Stimulus from the controlled reference (all amplitudes V):

| n | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Input, zero-extended |0|3|0|0|0|0|
| Full output |0|1|1|1|0|0|

Explain peak, duration and event-timing changes. Does the smaller output prove that a physical impact weakened?
**Answer:** peak 3→1 V (1); support spreads one→three samples (1); response centroid moves 1→2, a one-sample delay under this reference (1); argmax selects first equal maximum and is not a reliable delay estimate here (1); no physical weakening proven because output comes from imposed processing of the same input (1). Do not award a generic “noise removed” statement.

## Q5 — Result interpretation, CLO4, 4 marks
Stimulus: x=[6,6,6,6,6] V, zero history assumed, M=3. The first five causal output values are [2,4,6,6,6] V. A report describes “sensor warm-up drift during the first 2 ms.” Evaluate it.
**Answer:** startup arises from zero padding (1); real prehistory is unknown (1); first complete window is n=2 (1); raw record/prehistory or justified initial-state handling is needed before a physical drift claim (1). Correctly describing startup without distinguishing model from reality earns at most 2.

## Q6 — Industrial scenario / evaluative selection, CLO4, 6 marks
A mechanical team needs peak transient amplitude; an operations team needs a stable slow-level display. Both receive a native-unit bearing vibration trace. An average makes the displayed trace smoother. Recommend use for each goal and identify information needed before engineering decisions.
**Answer/rubric:** averaging risks peak attenuation for the mechanical goal (1); preserve raw high-bandwidth data for that goal (1); an average may suit slow display if response latency is acceptable (1); quantify/check window duration and delay against the objective (1); request calibration, mounting/response and operating-condition context (1); no native-unit plot proves calibrated acceleration or a specific fault (1). Well-justified “no processing until requirements known” can earn full marks. No memorised library calls required.

## Q7 — Python interpretation, CLO3, 6 marks
Run `x=np.array([0.,3.,0.,0.]); h=np.ones(3)/3; y=np.convolve(x,h,'valid')`. A student plots y against `np.arange(len(y))/1000` and calls these the measured event times. Repair the time axis and supply numerical assertions for output and length. Explain what valid means.
**Model code:**
```python
fs=1000
n=np.arange(3-1,len(x))
t=n/fs
assert len(y)==len(x)-len(h)+1
assert np.allclose(y,[1.,1.])
assert np.allclose(t,[.002,.003])
```
**Rubric:** correct y (1); correct length assertion (1); endpoint indices (1); seconds conversion (1); only full-overlap windows (1); explicitly modelled outputs rather than newly measured event times (1). Equivalent code accepted; function-name recall alone earns no credit.

No answer claims the digital averaging model is an identified physical transfer function. Graph questions can use the generated notebook plots with the same model and units; the supplied numerical stimuli make assessment reproducible without a screenshot.
