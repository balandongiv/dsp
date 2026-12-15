# Lecturer guide — Week 1
## F. Demonstration and administration
Run Lecturer_Notebook.ipynb from this folder or package root. Install the centrally pinned environment before class: `python -m pip install -r Code_Validation/requirements.txt` from package root; launch with `jupyter notebook`. NumPy and Matplotlib are the only week-specific numerical/plot dependencies; shared loader dependencies are centrally documented. Restart kernel and Run All. No network is used in class. Students use Student_Notebook.ipynb; its default cells run completely and leave interpretation answers open. Notebook source contains no FFT, filter or unfamiliar array transformation.

Problem: determine which observations about measured machine activity are supported by the supplied record. Objective: inspect provenance, construct time axes, label plots and make a qualified handover. Preprocessing: none beyond conversion to a finite 1-D floating array and time crop; no amplitude normalisation, calibration guess, noise injection or resampling. Exact producer/units/rate are reported at runtime. Change only start and view duration, within the existing record. Students predict whether a narrower view changes acquired information, then run it. Expected observation: same samples appear with more temporal detail; precise waveform appearance is data-dependent. They must describe what actually occurs, not copy an expected “impact.”

Troubleshooting: a missing local data file is a preparation failure, not permission to silently substitute synthetic data. If root discovery fails, open from this week directory/package root. If a crop is empty, check units and choose an interval within the printed first/last times. If unit is relative amplitude, do not relabel Pa, dB SPL or m/s². If finite checks fail, stop and ask data steward to document missing-value handling. The six-point reference is explicitly synthetic arithmetic used to verify the time-axis code; it is not presented as measured industrial data.

## G. Dataset documentation and fallback
This week uses the exact measured signal returned by `shared.course_data.load_signal()`. Source identity, original URL, download verification, licence, recording sensor and original filename, sample rate, extraction indices, checksum, transformations and distribution rights are controlled centrally in `01_Datasets/Dataset_Catalog.md`, `Dataset_Licences.md` and `Data_Validation`. Read those records before teaching; `provenance`, `fs`, `unit` and `measured` are printed in both notebooks. If a centrally verified source is unavailable, use a properly attributed locally prepared subset through the same helper. Do not substitute CWRU while clearance is pending. There is no secondary independent dataset invented for this week. With no verified measured file the measured investigation is blocked; the labelled six-point example remains useful for arithmetic only, and the lesson cannot meet its full real-data objective. Runtime target <30 seconds on a normal laptop; report actual author execution separately. The source may lack calibration/field deployment context: that limitation is itself assessed, not hidden.

## I. Teaching risks and improvements
- Mathematics: sample index versus time and N versus N−1 dominate. Show the six-point table before a dense trace.
- Programming: arrays, slicing and notebook working directories. Supply complete cells and paired execution; no demand to program a DSP algorithm.
- Visualisation: connecting discrete samples suggests a continuous reconstructed truth; explain it is a display convention. Different y-axis limits can mislead comparisons: keep units and report crop limits.
- Scope: do not add “just a quick FFT,” RMS or denoising; later weeks own them. Explain rate only to build time; adequacy is Week 2.
- Elective overlap: omit microphone/accelerometer construction and mechanical resonance derivations.
- Time: 35 minutes includes loading, questioning and plot interpretation; do not spend it on installation. If launch fails, lecturer demonstrates while students complete metadata/handover tasks; do not claim independent practical completion.
- Advantage: auditable, accessible workflow with authentic values. Disadvantage: less visually dramatic than a transform and cannot establish a fault. The final handover makes restraint an active scientific skill, not a refusal to answer.

## Student-comprehension preparation (author prediction, not an independent simulator review)
Five likely questions: Why divide by fs? Why is last time (N−1)/fs? Are microphone values pressure? Is every irregularity noise? What extra evidence establishes a fault?
Three misconceptions: digital means exact; zoom adds acquired resolution; a visible transient uniquely identifies damage.
Two hard points: electrical versus physical units; an observation versus a supported mechanism. Improvement: label every stage in different units and require two plausible explanations for one observation.
Comprehension check: at fs=1000 Hz give t[3]; explain whether a relative-amplitude trace permits Pa; state one item needed for a maintenance recommendation. Answers: 0.003 s; not without calibration; e.g. matched operating reference/inspection. Achievability: provisionally plausible in 120 minutes with prepared environment; real student timing not performed. Independent H/J reviewers must assess the actual files.

## J. Five essentials, three errors and next week
Remember: start from a physical question; record what the sensor measures; preserve provenance/units; turn indices into seconds with the documented clock; separate observation from diagnosis.
Avoid: inventing calibration; treating a dense line as proof of continuous information; diagnosing damage without operating/reference evidence.
Industrial contribution: a defensible measurement handover enables engineers to choose the next investigation without false precision. Week 2 asks whether the original sampling rate could preserve the required dynamics: this week’s time axis alone cannot answer that.

## Selected measured source — verified preparation record
| Field | Selected source |
|---|---|
| Name/producer | Paderborn KAt Bearing DataCenter; Chair of Design and Drive Technology, Paderborn University |
| Original page | https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter |
| Download | https://groups.uni-paderborn.de/kat/BearingDataCenter/K001.rar ; actual download/archive extraction/MAT parsing recorded by dataset steward |
| Original member/channel | `K001/N15_M07_F10_K001_1.mat`; `vibration_1` |
| Format/use | Prepared `.npz`, full 256001 samples, no filtering/resampling/scaling/cropping; classroom display crop only |
| Sampling | Nominal 64000 Hz per producer publication; original exported time vector has small interval variations. Notebook uses explicitly nominal time n/fs, not a claim of perfect original timestamps. Full record approximately 4 s. |
| Units/sensor limits | Instrumented test-rig vibration channel; native amplitude, physical calibration unverified. Do not label m/s² or infer absolute severity limits. |
| Conditions | K001 healthy; N15_M07_F10. Healthy test-rig reference, not an in-service factory diagnosis. |
| Licence | CC BY-NC 4.0; retain attribution and noncommercial restriction. Original producer attribution and hashes in `01_Datasets/prepared/paderborn_healthy.json`. |
| Classroom use | Inspect full record and 50 ms view; provenance/unit/clock audit, not fault identification. Data are local; no student authentication/download needed. |

Attribution: Lessmeier, Kimotho, Zimmer and Sextro (2016), *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification*, PHM Society European Conference. Producer publication: https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf . A teaching repackaging retains the original dataset identity; it is not a new original dataset.
