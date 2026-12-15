# H. Assessment and marking guidance
Formative pool; in-class choose Q1/Q4/Q6/Q7 rather than deliver all seven as a second examination. Mathematical, conceptual, practical and evaluative evidence are distinguished. Total pool 30 marks, not approved summative weight. Accept scientifically justified alternatives with explicit assumptions; do not grade function-name recall.

## Q1 Conceptual / mathematical — CLO1, 4 marks
An acquisition records 2000 values at fs=1000 Hz. State interval, Nyquist frequency, last timestamp and half-open acquisition duration.
Answer/rubric: 1 ms (1); 500 Hz (1); 1.999 s with index starting zero (1); [0,2) s, duration 2 s (1). No credit for a numerical value lacking the requested meaning/units.

## Q2 Conceptual — CLO1, 3 marks
Why does fs=2B not guarantee recovery of an arbitrary-phase tone at B? Give a specific example.
Answer: a 100 Hz zero-phase sine at 200 Hz has sin(πn)=0 at all samples (2 for valid example and phase); therefore different inputs give identical samples, and strict bound/band limitation plus practical protection is required (1). A cosine alone is not a valid all-zero example.

## Q3 Conceptual — CLO4, 3 marks
An engineer proposes low-pass filtering stored 200 Hz data to remove a 180 Hz source's alias. Can the original be uniquely recovered?
Answer: no unique recovery from these samples alone (1); 180 Hz and 20 Hz cosine give the same samples (1); original protection must precede ADC or additional independent prior/measurements are required (1). Merely making the trace smoother earns no recovery credit.

## Q4 Numerical plot stimulus — CLO4, 4 marks
Plot A in the notebook overlays a 180 Hz continuous reference and samples acquired at 200 Hz. Plot B overlays the same sample dots and a 20 Hz reference. At n=0…5 the observed acceleration values, m/s², rounded are [1.000,0.809,0.309,−0.309,−0.809,−1.000]. Which reference matches the dots? Does the sampled trace prove which physical vibration occurred?
Answer: both match (1); alias magnitude 20 Hz (1); no unique physical inference (1); need independently known input bandwidth/analogue acquisition response or higher-rate corroboration (1). Stimulus is numerical and generated in both notebooks, not an unspecified future plot.

## Q5 Result interpretation — CLO1/CLO4, 4 marks
Two one-second acquisitions of the same hypothetical 180 Hz sinusoid use 200 Hz and 500 Hz. A technician says the latter has “more information because it lasts longer.” Evaluate. Then explain why straight lines at 500 Hz still look angular.
Answer: equal durations, different numbers of samples (1); 200 Hz aliases while 500 Hz meets ideal tone-band bound (1); about 2.78 samples/cycle is visually sparse (1); straight connections are not ideal band-limited reconstruction, so visual angularity alone does not disprove recoverability (1). Do not require reconstruction code.

## Q6 Industrial selection — CLO2, 7 marks
Measure motor housing acceleration from 0–400 Hz. A known 1800 Hz interferer is present. Available sample rates: 800,1000,5000 Hz. A supplied analogue low-pass specification is flat within the required tolerance to 400 Hz and reaches the necessary rejection by 1600 Hz. For this exercise choose a conservative acquisition policy requiring that specified rejection be reached by Nyquist. Select a rate, justify the filter position, and identify missing evidence before fault diagnosis.
Answer/rubric: reject 800 (equals ideal threshold, zero transition room) (1); reject 1000 under supplied policy because 1600>500 (1); select 5000 since Nyquist 2500 Hz exceeds rejection edge 1600 (1); filter before ADC (1); 1800 Hz is below 2500 and would be directly sampled unless attenuated, not aliased at that rate; provided filter may remove it outside wanted band (1); specify calibration/mounting, operating speed/load or actual interference attenuation (1); no confirmed fault from a peak/trace alone (1). Rate choice without filter response is incomplete. No claim 5000 is universally necessary: other sharper filters/specifications could justify a different design.

## Q7 Python interpretation — CLO4 with guided practical reinforcement, 5 marks
Run the supplied arrays with f=120 Hz and fs=200 Hz, then compare against a cosine at the predicted alias. Report predicted alias, maximum absolute numerical difference, and explain why comparing an original measured record with `x[::8]` needs a changed time axis and protection step.
Answer: 80 Hz (1); equality difference near floating-point precision, typically below 1e−12 for one second, using correct phase (1); new fs=original fs/8 (1); prefilter before discarding points to control new aliasing (1); cannot claim that operation repairs original ADC aliases or proves a particular physical source (1). Do not award credit solely for executable code.
