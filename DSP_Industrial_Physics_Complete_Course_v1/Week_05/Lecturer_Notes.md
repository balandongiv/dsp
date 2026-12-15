# Week 5 lecturer guide
## F. Guided investigation and execution
Question: does a short, causal average retain the peak and timing required for transient measurement? The controlled voltage pulse establishes ground truth; the same operator on measured bearing vibration is a transfer task. No physical sensor response is identified from these data.

Before class: from the course root install the centrally tested requirements (`python -m pip install -r Code_Validation/requirements.txt`), open Jupyter, restart kernel and run all cells. Do not spend teaching minutes downloading the original archive. Both notebooks locate the package root by COURSE_MASTER.md and use the strict shared loader; absent real data raises an error, never synthetic substitution. Libraries used here: Python, NumPy, Matplotlib, pathlib and the shared loader (pandas imported there). Student code is complete and runnable; interpretation prompts precede execution and model answers appear only in the lecturer version.

Demo sequence within 35 minutes: inspect metadata and label native units; predict the controlled response; check [0,1,1,1,0,0] against the three-tap model; plot complete output and valid-region markers; apply to the first 4096 measured samples without scaling or detrending; change odd M from 3 to 9. One controlled plot and one two-panel measured comparison, then a compact numeric parameter table. No FFT, filter design or second denoising algorithm.

Expected controlled result: peak 3→1 V, one nonzero input sample becomes three outputs; total sum remains 3 V-samples (not energy), response centroid moves from n=1 to n=2. Finite full output contains six points. The index returned by argmax is 1 for both input and first output maximum: this is why argmax alone does not measure the symmetric response delay. Valid output represents endpoints n=2,3 and is [1,1] V. Measured output is modelled processing of an authentic trace, not a second acquired measurement; larger M changes amplitude and shape and may attenuate useful variation.

Troubleshooting: root not found means the notebook was moved outside the intact package; restore folder or launch from package root. Missing subset: restore prepared data from central reproducible instructions, do not invent units. Import failure: select the tested kernel. M>N: use a shorter model, not a negative valid length. Plot mismatch: `full` has N+M−1 times, `valid` uses t[M−1:], and `full[:N]` is the causal zero-history output at input times. Never substitute `same` and claim alignment is unchanged. Unexpected first-sample ramp comes from assumed zero history, not proof of machine warmup.

Parameter task: change M to 9, predict a peak of 3/9 V for the isolated pulse and centroid delay 4 samples. For the measured record, use the same time interval and ask what cannot be recovered by visual inspection. Suggested industrial answer: preserve raw data and obtain sensor calibration/response and matched operating conditions before interpreting transient amplitudes.

## G. Dataset documentation
Selected measured transfer trace: Paderborn KAt Bearing DataCenter; producer Chair of Design and Drive Technology, Paderborn University. Experimental electromechanical bearing test rig, healthy K001. [Original source](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter); [original archive](https://groups.uni-paderborn.de/kat/BearingDataCenter/K001.rar). Central dataset reviewer downloaded/extracted/loaded the archive and recorded hashes in `01_Datasets/prepared/paderborn_healthy.json`; author independently loaded the prepared array for this lesson. No account is needed for the documented successful download; future access is not guaranteed.

Licence CC BY-NC 4.0, attribution Lessmeier, Kimotho, Zimmer and Sextro (2016), PHM Society European Conference, “Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification.” Retain attribution and licence with the subset and derivative plots; noncommercial restriction needs checking for other uses. The subset is not a new original dataset.

Original member `K001/N15_M07_F10_K001_1.mat`; prepared NPZ keys used by loader: x, fs, t, unit. Signal is vibration_1, 256001 samples; nominal rate 64000 Hz from producer publication. Original exported time vector has small variation; lesson explicitly uses nominal sample-index/fs timing. Native amplitude calibration is unverified, so neither g nor m/s² is reported. Condition code describes nominal 1500 rpm, 0.7 Nm, 1000 N; do not infer the record is a factory fault investigation. Central JSON retains detailed provenance, original time, hashes and transformation history. Lesson takes first 4096 samples (~0.064 s), no amplitude scaling, filtering or resampling before its explicitly applied convolution. Memory and compute are modest; author runtime is recorded in Review_Report, not a hardware guarantee.

Fallback: bundled verified prepared record avoids network dependence. If it is absent, only the controlled voltage reference can be taught and the measured component is explicitly unavailable; do not quietly relabel simulation as measured. x=[0,3,0,0] V at 1000 Hz is a uniquely transparent educational reference because its entire full output can be calculated by hand. It is synthetic, not a physical voltage acquisition.

## I. Teaching risks, advantages and improvements
- Hardest mathematical parts: n−k indexing and differentiating finite recording from an infinite signal. Use a three-slot history diagram and hand calculation before Python.
- Programming: plotting a cropped array against the wrong time vector. Print lengths and require t[M−1:] for valid mode.
- Misleading visualisation: output appears smoother and therefore “more accurate.” Keep raw/output scales fixed and highlight the known pulse peak reduction.
- W4 overlap: mean is retrieved only to define a processing response; do not repeat rolling RMS. W9 owns design and frequency response. W14 owns noise-versus-transient performance comparisons across algorithms.
- Elective coordination: impulse response may occur in circuits or vibration; retrieve meaning but retain discrete indexing and finite boundaries as the new skill.
- Time risk: students may seek a convolution derivation. Keep weighted sum essential and offer the textbook as optional reading. Three-tap model and one parameter change fit the allocated time; actual delivery requires a student pilot.
- Advantage: exact small numbers make errors visible; later measured trace tests transfer. Disadvantage: simple averaging cannot represent arbitrary sensor dynamics. State this before the industrial inference task.

## J. Lecturer summary
Five essentials: (1) response to one sample characterises a fixed linear zero-state model; (2) convolution weights present/past input; (3) full output length includes assumed continuation; (4) valid mode changes both length and time axis; (5) smoothing can destroy useful event amplitude and timing.
Three mistakes: applying LTI to clipping without qualification; plotting valid output from time zero; interpreting a cleaner-looking trace as improved physical truth.
Industrial relevance: justify whether the processed measurement retains the observable needed by collaborating engineers. Next week asks which periodic components occupy a record; this week provides the warning that processing can reshape what a spectrum later displays.

## Revised core/supplied delivery rule — J review
The centroid computation is supplied validation code. Students interpret one response delay and one boundary effect; they do not derive or reproduce weighted-centroid code.
