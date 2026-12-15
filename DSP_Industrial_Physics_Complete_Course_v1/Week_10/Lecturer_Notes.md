# F. Lecturer guide and G. Dataset
Investigation: satisfy the same W9 magnitude/timing specification with one compact recursive design and decide what is sacrificed. Keep requirements visible; do not reintroduce passband/stopband or derive FIR design.

Install central tested environment with `python -m pip install -r Code_Validation/requirements.txt` before class. Libraries: NumPy, SciPy, Matplotlib; shared loader also imports pandas. Open notebook within intact course root/Week_10 and run in order. Both versions have runnable defaults and root discovery. Missing measured data is a hard error. Student prompts precede outputs; lecturer answers and troubleshooting are separate.

35-minute demonstration: 5 min inspect metadata/spec; 10 min design and actual response/poles; 10 min controlled pulse plus measured causal output; 10 min change required stop attenuation from 40 to 50 dB, predict order increase and compare. Only Butterworth SOS is designed; FIR coefficients reproduce the coordinator's supplied W9 solution as a fixed comparator, not a second design exercise. No mandatory forward–backward code.

Expected baseline: order 6, cutoff 2236.560951 Hz, 3 SOS. Maximum pole radius ~0.94513; actual dense-grid pass loss approximately 1 dB at 2 kHz and stop attenuation approximately 42.78 dB at 5 kHz. Passband group delay about 0.274–0.455 ms, versus FIR constant 0.78125 ms. Verify actual printed values rather than treating rounded figures as exact constants. At 50 dB stop requirement order increases; changed cutoff and phase must be re-evaluated. Lower section count is not a hardware speed/power benchmark.

Reference pulse at t=10 ms is a controlled dimensionless one-sample event, not acquired acceleration. Its causal IIR response can ring and shift the output maximum; compare its complete shape with the FIR and avoid interpreting a single peak as a universal delay. The measured 8192-sample excerpt is processed as acquired, with zero initial state; first 2 ms are highlighted as a caution, not certified sufficient settling for every case. Under repeated-block streaming, states must carry forward; resetting to zero each block creates artificial transients.

Troubleshooting: root lookup fails outside intact folder. Missing subset must be restored, never fabricated. cutoff/fs mistakes occur if fs omitted from either API. Large polynomial coefficients or unstable output: use SOS and inspect actual poles/finite results. Long-tail/first-edge effects: state assumptions matter. Theoretical stability does not eliminate clipping/overflow; data magnitude and hardware arithmetic need checks. The independent verifier must inspect plots and execute both versions.

## Dataset record
Paderborn KAt Bearing DataCenter, Chair of Design and Drive Technology, Paderborn University. [Source](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter), [archive](https://groups.uni-paderborn.de/kat/BearingDataCenter/K001.rar). Central E downloaded, extracted and parsed the archive; author runs verify local prepared loading, not a separate original download. Successful original access required no account/payment; future access may change.

Original `K001/N15_M07_F10_K001_1.mat`, vibration_1, 256001 points at documented nominal 64000 Hz. Prepared `01_Datasets/prepared/paderborn_healthy.npz`; `load_signal()` returns x/fs/unit and provenance, with full audit in adjacent JSON. Native amplitude calibration unverified: no g or m/s² claim. Healthy controlled research rig, nominal condition N15_M07_F10; no industrial fleet/anomaly ground truth. The first 8192 points (~0.128 s) are selected for this lesson without resampling or scaling; plotted filtering is explicitly an imposed transformation. Original exported timestamps have small variations; standard DSP analysis here uses documented nominal sample-index timing, with originals retained centrally.

CC BY-NC 4.0; preserve attribution and noncommercial restriction: Lessmeier, Kimotho, Zimmer and Sextro (2016), “Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification”, PHM Society European Conference. Retain JSON, licence and citation with excerpts/plots. This is an excerpt of that dataset, not a separately originated dataset. Central catalogue includes actual archive/member hashes and validation evidence.

Fallback is the bundled verified subset. If absent, explicitly teach only the controlled reference and record the real-data component unavailable; no silent synthetic fallback. Controlled pulse is justified because the true event time/support are known; measured data cannot reveal a ground-truth sensor impulse response without separate experiments. Runtime is measured in Review_Report; ordinary arrays and three SOS are modest, not a student-hardware guarantee.

## I. Risks and improvements
Hard concepts: recursion does not imply infinite computation; phase/group delay does not uniquely predict arbitrary pulse peaks. Show one recurrence number before code, and refer to group delay as a frequency diagnostic. Pole interpretation is supporting, with no polynomial algebra. New programming concepts: array masks, SOS rows and phase unwrap; scaffold them rather than ask students to implement loops.

Misleading graphs: deep stopband phase is unreliable and not plotted as a meaningful delay; both response plots use Hz and dB; native-unit signal remains native-unit. Apparent smoothness is not a diagnostic objective. Boundaries: W9 owns specifications/FIR design; retrieve them; W10 adds recursion/stability/phase; W14 later evaluates denoising preservation across methods. Optional offline warning must not expand into another demonstration.

Advantage: common spec enables defensible comparison. Disadvantage: the teaching band is not independently established as best for bearing diagnosis; state that limitation before industrial recommendations. Prepared code protects the 120-minute budget, but actual student piloting is still required.

## J. Summary
Remember: (1) recursive output uses previous outputs; (2) SOS reduces numerical implementation sensitivity; (3) verify actual response and poles; (4) stable does not mean undistorted; (5) offline forward–backward changes magnitude and requires future samples.
Avoid: omitting fs; reporting one universal IIR delay; calling causal streaming equivalent to offline zero-phase processing.
Industrial contribution: connect processing requirements to physical observables and implementation constraints. Next week uses correlation for timing; waveform distortion and startup can bias apparent delay, so keep raw traces and document processing.

## Revised core/supplied delivery rule — J review
Pole extraction, phase unwrap/gradient and dense response assertions are supplied diagnostics. Students are not required to implement or trace these internals. Core output: a compliance table plus one phase/timing statement for the same specification; do not introduce a second IIR family.
