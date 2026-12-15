# E. Theory and mathematical interpretation
Notation: n and k are integer sample indices (dimensionless); fs is sampling rate in Hz; Ts=1/fs is seconds/sample; x[n], y[n] have measurement unit U. h[k] is dimensionless for the same-unit digital averaging stage used here. A physical transfer between different quantities would give h output-units/input-units instead. The digital unit impulse is an array value, not a continuous-time Dirac delta or an infinitely large force.

## Essential — sample timing and impulse
**t_n=n/fs.** t_n is seconds relative to the record origin; n starts at zero. Use only for uniform, uninterrupted samples with known fs; not for irregular timestamped data. At fs=1000 Hz, n=5 means 0.005 s. Common error: plotting sample number as seconds.

**δ[n]=1 if n=0 and 0 otherwise; h[n]=T{δ[n]}.** T denotes the system operator and h its response from zero initial state. A one-sample dimensionless input tests a digital stage; a physical impulse experiment needs appropriate amplitude, bandwidth and units. h describes an LTI system, not any arbitrary changing system. A three-point average responds [1/3,1/3,1/3] to δ. Common error: treating an impulse response as the noise of the sensor.

## Essential — assumptions before convolution
**T{a x_1+b x_2}=aT{x_1}+bT{x_2}.** a,b are dimensionless scalars; x_1,x_2 are input arrays in U; T output is in U. This is linearity: scale and add inputs, then process, or process separately and combine. Assumes no saturation, adaptive setting or amplitude-dependent response over the tested range. For the average, twice a 3 V single-sample pulse gives twice its 1 V response. A clipping stage at ±1 V fails because clipping 2×0.8 V gives 1 V whereas 2×clipping(0.8 V)=1.6 V. Do not apply the identity to arbitrary instrument ranges. Common error: a straight-looking graph proves linearity.

**T{x[n−n0]}=y[n−n0].** n0 is an integer shift; y=T{x}; signals are compared with compatible full histories. Time invariance means moving the event does not change the response shape or gain. Use for a fixed processing stage; not where auto-range gain or thermal drift changes response. A pulse shifted from sample 2 to 7 shifts this model response five samples. Common error: time invariance means the output is constant.

## Essential — finite discrete convolution
**y[n]=Σ(k=0 to M−1) h[k]x[n−k].** M is impulse-response length; coefficients h[k] weight present and past input; n−k is the input's sample index. Causal means h[k]=0 for k<0: no future input required. This formula is a discrete sum, without multiplying by Ts. It implements the stated digital stage. Numerical approximation of a continuous convolution integral is a different convention and may require Ts.

Use for a fixed, linear stage with stated initial conditions; do not infer that a clipped or drifting sensor follows this model. For a finite N-sample record assume x[n]=0 outside 0…N−1 only for the displayed full result. If the real preceding input was nonzero the first M−1 outputs are not reliable estimates of physical startup. The tail beyond N−1 models response after an assumed zero-valued continuation; it is not newly observed data.

Worked voltage example: x=[0,3,0,0] V, h=[1/3,1/3,1/3]. y[0]=0; y[1]=(0+0+3)/3=1 V; y[2]=(0+3+0)/3=1 V; y[3]=(3+0+0)/3=1 V; y[4]=0; y[5]=0. Full result length is six. The 3 V narrow event becomes three 1 V samples: reduced peak and broadened support, not removal of an identified fault.

## Essential — moving-average response
**h[k]=1/M for k=0,…,M−1**, otherwise zero; **y[n]=(x[n]+…+x[n−M+1])/M**. M is positive integer sample count; M/fs is the window duration convention used here (support endpoints are separated by (M−1)/fs). Sum(h)=1 preserves a constant level once the window is fully populated. At M=3, fs=1000 Hz, a 6 V constant produces [2,4,6,6,…] V with assumed zero history, then stays 6 V. Do not interpret the startup ramp as measured physical drift. Large M may conceal brief useful peaks; independent zero-mean noise reduction requires extra assumptions and is not a guarantee for arbitrary interference. Common error: averaging preserves both constant level and every event peak.

## Essential — output length, crop and alignment
**N_full=N+M−1** and **N_valid=N−M+1 for N≥M**. N is input length; full counts all overlaps after zero extension; valid retains only complete windows. Valid output j represents causal endpoint n=j+M−1 and is plotted at t[n], not at t[j]. For N=100, M=3: 102 full samples and 98 valid samples at n=2…99. Use these formulas for nonempty one-dimensional finite arrays; do not apply N−M+1 unchanged when M>N. NumPy swaps operands as needed; class code requires M≤N. `same` is a centered crop of length max(N,M), not automatically a causal output at the original timestamps.

## Supporting — response centroid, not a universal peak delay
**d=(M−1)/2 samples; τ=d/fs seconds** for a symmetric causal moving average. d is the centroid of the coefficient weights; τ is its linear-phase group delay where the response is nonzero, with frequency-response theory deferred to W9. Here interpret d using the weight positions. At M=3, fs=1000 Hz, weights sit at 0,1,2 with centre 1: τ=1 ms. For a single impulse the broadened output has a plateau, so argmax picks the first equal maximum and is not the delay. Do not promise every arbitrary waveform peak shifts by exactly τ; overlapping events and attenuation may change peak shape. Core assessment uses centroid for an isolated nonnegative controlled pulse only.

Advanced, excluded: continuous-time convolution derivation; z-transforms; proofs of LTI representation; filter specification/design; frequency-response calculations. All equations above are applied or interpreted, not derived at length.

Sources: [NumPy convolve documentation](https://numpy.org/doc/stable/reference/generated/numpy.convolve.html), API modes and lengths; Julius O. Smith, [Convolution Representation](https://www.dsprelated.com/freebooks/filters/Convolution_Representation.html), LTI formulation. These support the model and implementation, not claims about deployment in a named factory.

### Ownership clarification after integration review
Week 5 requires only the weighted centre of coefficient positions for the isolated-positive-pulse example. This is a geometric interpretation, not a general group-delay result. Week 9 owns phase and constant group-delay interpretation for the selected symmetric FIR; Week 10 owns frequency-dependent IIR delay. Peak location is not interchangeable with centroid.
