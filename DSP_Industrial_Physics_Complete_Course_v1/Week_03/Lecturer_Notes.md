# F. Guided demonstration and facilitation
**Question:** which ideal amplitude representation meets a small-change objective while preserving headroom? Teach the synthetic PV trace first because its exact pre-quantisation input is known. Follow with one short measured-transfer comparison to expose unit and provenance issues.

Administrative preparation: create the course environment using Code_Validation/requirements.txt; the notebook itself needs NumPy and Matplotlib plus the shared helper's dependencies. Start Jupyter at the package root or Week_03. Restart and Run All. Local course data must be prepared before class; there is no silent synthetic replacement. Students use the runnable Student_Notebook, whose interpretations are intentionally unanswered. Lecturer_Notebook adds answers after questions.

Workflow: inspect metadata → predict range/step effects → execute a declared ideal quantiser → compare an input/quantised trace and residual → change bit depth/range → transfer the same amplitude logic to authentic measured data in native units. No detrending, filtering or conversion to volts is justified for the measured recording. Existing acquisition is retained; requantisation is an added controlled transformation. Plot only a short excerpt for readability, but compute over the entire loaded record.

Expected reference observations: 0–40 V/12-bit Δ=9.765625 mV and a 41 V region clips. Increasing bits to 16 retains overload. Increasing range to 0–50 V covers 41 V but at 12 bits Δ=12.20703125 mV. All valid midpoint residuals stay within half a step; overload residuals need not. The 20 mV step's visibility is not a guaranteed calibrated detection claim.

Parameter task: students change bits=12 to 10 and upper=50 to 80, predict Δ first, then interpret. Decision question: choose a range/bit specification for ≤15 mV ideal step and ≥10% headroom over 41 V. A 0–50 V 12-bit option meets these two numerical constraints, but full measurement acceptance still needs noise/calibration specifications. Model answers belong after discussion.

Troubleshooting: a missing helper/data error means preparation is incomplete; do not relabel synthetic data as measured. A bound assertion failing only in overloaded data is expected if the mask was omitted. All points reconstruct at midpoints, so a zero input reconstructs at half-step; this convention is not an unwanted DC calibration claim. A measured signal of zero span cannot provide a useful quantisation comparison; investigate the selection rather than divide by zero. Reducing display points is not downsampling analysis.

# G. Dataset documentation and provenance
**Controlled PV voltage reference:** generated locally by supplied code, author B3, 2026, 2 s at 1000 Hz. Model: 20 V baseline with a small 0.02 V step, 0.10 V sinusoidal variation and a deliberately inserted 41 V overload. Values are V by model definition, not actual PV observations. No download, login or external licence is required for this authored signal. It demonstrates a clear initial condition impossible to know exactly from a noisy field record. Do not claim industrial performance validation.

**Measured transfer source:** `shared.course_data.load_signal()` centrally selects and documents an authentic, bundled measurement. The notebook prints its provenance, sampling rate, native unit and measured flag. The prepared teaching subset retains its parent dataset identity; the authoritative exact original/download URL, selected channel/indices, licence, file hash and access tests are in `01_Datasets/Dataset_Catalog.md`, `Dataset_Licences.md`, and `Data_Validation/`. The initial assignment anticipated audio; the current shared selection is Paderborn K001 vibration, not an acoustic recording. Use the actual metadata, never a hard-coded acoustic/PV unit. Sensor amplitude calibration is not presumed when metadata identifies native units. Uniform requantisation uses a symmetric span in those native units based on observed maximum; this demonstrates an added transformation, not a recommended acquisition headroom choice based solely on observed history.

The notebook verifies finite one-dimensional data, positive rate and `measured=True`, then makes a 0–40 ms display. Primary reference is 2000 samples; runtime target under a minute; execution evidence appears in Review_Report. Missing real data is a blocker for the measured-transfer cell, not permission for a quiet substitute. The controlled reference remains a transparently labelled fallback for the concept only. An authentic source does not prove fault diagnosis or disclose its original ADC accuracy.

# I. Teaching risks, alternatives and improvements
- Mathematics: distinguish bin width from both endpoint levels; draw four bins before formula. Use half-open convention consistently.
- Python: floor and clip are operations, not new algorithm projects; supply working code. Ask students to change parameters, not implement quantisers from scratch.
- Plotting: a 20 V offset can hide 20 mV changes. The second plot zooms near a small step; read actual axes. Saturation is more readily visible in the full trace.
- W2 overlap: time quantisation is a 1-minute retrieval only. W4 owns RMS/noise summaries; supporting uniform-error model is omitted if overloaded.
- Electives: microcontrollers may teach ADC codes; coordinate interpretation versus register programming. No electronics lab added.
- Misconceptions: more bits repair clipping; resolution equals accuracy; quantisation error is always independent white noise.
- Feasibility: one voltage investigation and a brief transfer check only. Do not turn background applications into three additional Python activities.
- Tradeoff: exact controlled input enables assertions but lacks industrial variability; measured transfer grounds the same operation without pretending to know the analogue truth.

# J. Lecturer summary
Five essentials: time sampling and amplitude quantisation differ; span and bits set ideal step; codes stand for bins; overload loses information; calibration/noise still govern reliable measurement. Avoid applying half-step outside range, promising accuracy from bits, or renaming native signal units. Industrial physicists translate amplitude requirements into defensible acquisition choices with engineers. Next week separates mean, variability and RMS: residual fluctuation is not automatically random measurement noise.

# Diagnostic student-comprehension preparation (author simulation, not independent review)
Five likely questions: Why 4096 not 4095? Why reconstruct at the midpoint? Can averaging fix 41 V clipping? Does a 20 mV difference always change a code? Why is the measured trace not in volts?
Three misconceptions are listed above. Two difficult parts: endpoint choice in the floor operation; differentiating input-referred resolution from total accuracy. Improvements adopted in this draft: explicit four-bin example and separately masked overload errors. Short check: explain why a 16-bit 0–40 V channel still fails the 41 V requirement; calculate the 12-bit 0–50 V step. Answers: overload independent of bits; 12.20703125 mV. Timing remains provisional, not evidence of real student mastery.

## G. Frozen measured subset record used in author execution
- Name/producer: Paderborn KAt Bearing DataCenter, Chair of Design and Drive Technology, Paderborn University; healthy K001 test rig, N15_M07_F10.
- Official page: https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
- Actual archive: https://groups.uni-paderborn.de/kat/BearingDataCenter/K001.rar ; central manifest records successful HTTP download, archive extraction and scipy loadmat inspection, no payment/login in that recorded path.
- Attribution: Lessmeier, C.; Kimotho, J. K.; Zimmer, D.; Sextro, W. (2016), *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification*, PHM Society European Conference.
- Licence: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/ ; noncommercial educational redistribution retains attribution, source and modification notice; review intended commercial distribution separately.
- Original member: `K001/N15_M07_F10_K001_1.mat`; variable `vibration_1` from instrumented bearing vibration measurement, retained as x in `paderborn_healthy.npz`; native amplitude calibration unverified. Never label as calibrated acceleration.
- Full 256001 samples retained; nominal 64000 Hz, approximately 4 s. Original HostService t has slight export step variation and is retained centrally. This lesson uses sample index divided by nominal rate; it does not infer propagation timing or exact hardware timing jitter.
- Prepared SHA256: `1e8297169511c24050530eac14c853395e968a0d91bd8c4d95fdec3bb25b796d`; no filter, amplitude scaling or cropping during subset preparation. Quantisation in Week 3 is an explicitly additional educational transformation.
- Notebook use: x only; no bearing-health classification or claim to identify the original ADC resolution. Author load verified finite x, shape, rate, measured flag and quantisation bound. Classroom files fit ordinary RAM; see execution record for runtime. Original archive download is an administrative preparation, not a student task.

## Revised core/supplied delivery rule — J review
Core: complete the PV range/step table and identify overload. Cap the measured requantisation transfer at 5 minutes inside the existing parameter/transfer allocation; it needs no second written case.
