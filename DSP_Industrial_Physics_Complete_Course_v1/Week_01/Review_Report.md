# Week 1 author self-check — v0.2
Canonical baseline read: AUTHOR_BRIEF v0.2; COURSE_MASTER v0.2; CURRICULUM_MAP, CLO_ALIGNMENT, TOPIC_BOUNDARIES and REVIEW_LOG v0.1. User approval authorises development; final readiness remains gated.

- A–J cross-references and eight requested files supplied.
- Exact 120-minute allocation verified by summing 15+25+20+35+20+5.
- Primary CLO1/2/4 only; scaffolded Python does not inflate CLO coverage.
- One primary measured inspection; two supplementary scenarios clearly labelled. No FFT/filter/stats topic duplication.
- Essential time axis and supporting duration/calibration equations define units, conditions, limits and worked values.
- Seven assessment items include actual numerical stimuli, marks/types/CLOs and model answers.
- Both notebooks executed successfully in separate fresh Python subprocesses, all code cells sequentially, Matplotlib Agg: lecturer 0.678 s, student 0.569 s. Measured loader returns 256001 finite values, fs=64000 Hz, native amplitude (calibration unverified); all time-axis and six-point reference assertions pass. No independent verification claimed.

## Open review gates
Dataset steward supplied the Paderborn preparation/provenance record; local loader works. Independent F execution, D/G/C/J/I/H/K specialist review, two substantive finding/revision/recheck passes and actual student delivery timing are pending. No numeric quality score is fabricated. Provisional readiness: REVISION/REVIEW REQUIRED until those gates pass.

## Author execution environment and limitation
Python 3.12.14; NumPy 2.3.5; Matplotlib 3.10.8; pandas 2.2.3. Exact outputs in author_execution.json. A nbclient fresh Jupyter-kernel attempt failed before any user cell: environment socket error “Operation not permitted”, kernel died before kernel_info. Successful fresh-process execution is recorded precisely rather than presented as notebook-kernel execution. Notebook files are valid nbformat4 with cell IDs; outputs remain unexecuted in the distributed notebooks. Independent F must resolve/report fresh-kernel constraint. Original producer timestamps have small step variation; notes and code explicitly use nominal clock n/fs and preserve source original t.

## Student diagnostic revision — H pass 1
Keep this six-sample timeline beside the plot: sample indices 0,1,2,3,4,5 correspond to 0,1/fs,2/fs,3/fs,4/fs,5/fs seconds. There are five first-to-last intervals. Any calibration line is an optional supplied sensor model: explain one unit cancellation; do not treat native rig values as calibrated acceleration.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 18, 14, 13, 10, 10, 9), total=93/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
