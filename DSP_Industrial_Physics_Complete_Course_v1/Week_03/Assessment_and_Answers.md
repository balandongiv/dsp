# H. Assessment and answers — 30 marks
Use selected questions formatively inside the timed class. Remaining questions are an optional bank, not an extra required lab. Types: conceptual C, mathematical M, practical P, evaluative E. Primary CLO recorded per criterion; four authorised course CLOs only.

## Q1 — bin width (3 marks; CLO1; C/M)
A 12-bit uniform channel covers [0,40) V with midpoint reconstruction. How many codes, what code width, and why is 4095 not the denominator here?
**Answer/rubric:** 4096 codes (1); 40/4096=9.765625 mV (1); 4096 equal input bins, while 4095 intervals between two endpoint reconstruction levels would be another convention (1).

## Q2 — sampling versus resolution (3 marks; CLO1; C)
A colleague raises sampling from 1 kHz to 10 kHz while keeping a 12-bit 0–40 V amplitude model. Does the ideal amplitude step improve? Explain.
**Answer/rubric:** no (1); same bits/span imply same 9.765625 mV (1); sampling affects time representation/bandwidth, not this amplitude bin size (1). Oversampling strategies are outside this model, not a universal claim that averaging can never help.

## Q3 — accuracy (3 marks; CLO4; C/E)
A calibrated-voltage application needs ±10 mV accuracy. Is a 9.77 mV ideal step sufficient evidence of compliance?
**Answer/rubric:** no (1); distinguish step/half-step component from total error (1); identify two independent limits, e.g. reference/calibration/noise/gain drift (1).

## Q4 — actual result interpretation (5 marks; CLO4; M/E)
Use this exact result stimulus for a 2-bit [0,4) V midpoint model:
| Input V | 0 | 0.99 | 1 | 3.99 | 4 | 5 |
|---|---|---|---|---|---|---|
| Code | 0 | 0 | 1 | 3 | 3 | 3 |
| Reconstructed V | 0.5 | 0.5 | 1.5 | 3.5 | 3.5 | 3.5 |
Which inputs are flagged overload, and where does the half-step bound fail? Is exact 4 V necessarily a bound violation?
**Answer/rubric:** overload 4 and 5 V under declared half-open interval (2); Δ=1 V and bound 0.5 V (1); 5 V has residual −1.5 V, so fails (1); 4 V is overload but residual −0.5 V happens to equal bound (1). Overload flags and bound failures are not identical sets.

## Q5 — plot/result interpretation (5 marks; CLO4; E)
The notebook full-trace plot shows 20 V baseline and a short 41 V excursion. Its table reports: 12-bit 0–40 V step 9.765625 mV; 16-bit 0–40 V step 0.6103515625 mV; 12-bit 0–50 V step 12.20703125 mV. Both 0–40 V outputs flatten near 40 V; 0–50 V does not. Explain the cause and the best option for ≤15 mV step plus 41 V coverage.
**Answer/rubric:** clipping from insufficient span (1); added bits refine step but cannot increase range (1); 0–50 V 12-bit satisfies both stated numerical constraints (1); wider span coarsens step (1); need real instrument error/headroom evidence before acceptance (1).

## Q6 — industrial selection (6 marks; CLO2; M/E)
PV monitoring needs ≥10% headroom above 41 V and ≤15 mV ideal step. Options A: 12-bit 0–40 V, B: 12-bit 0–50 V, C: 12-bit 0–80 V. Select and justify; specify an additional measurement requirement.
**Answer/rubric:** required coverage 45.1 V (1); A insufficient (1); B Δ≈12.21 mV (1); C Δ≈19.53 mV fails step (1); choose B (1); independent requirement such as calibration/noise/safety/conditioning gain (1). No credit for a fault diagnosis.

## Q7 — Python result interpretation (5 marks; CLO4; P/E)
For the supplied function, the reference case returns `q=[0.5,0.5,1.5,3.5,3.5,3.5]` and `over=[False,False,False,False,True,True]`. A student asserts `np.max(abs(q-x)) <= step/2` over all points and gets failure. Repair the test, explain its scientific scope, and state whether requantising measured data reveals its original ADC bits.
**Answer/rubric:** select `~over` (1); `np.all(np.abs(q[~over]-x[~over]) <= step/2 + 1e-12)` (1); applies ideal nonoverloaded model (1); never verifies original analogue acquisition/calibration (1); cannot infer original bit depth from added requantisation (1). Students may show equivalent code; memorising a function name earns no extra marks.

Marking consistency: accept alternative range choices only with explicit parameter changes satisfying constraints. Distinguish observed code differences, physical explanation and verified accuracy. Seven questions test interpretation rather than derivations; Python implementation is guided practice, while this week's primary outcomes remain CLO1/2/4.
