# Week 8 review record — v0.2
Role B08 author; source/master boundaries and AUTHOR_BRIEF v0.2 read. Preserved Week03 assignment. Eight required files plus reproducible STFT preparation/fixture and inspected plots supplied. No curriculum topic expansion.

## Author substantive revision 1 — scientific interpretation
Identified major design risks: selecting a large measured sample could be confused with a labelled impact; comparing CWT colours with STFT could imply calibrated power. Revision: explicit largest-sample-only anchor, healthy research data and absent event labels; identical-window fixture equality asserts; independent colourbars and representation-specific magnitude labels; no PSD interpretation, no fault claim. Recheck: fixture and loaded excerpt match; actual localised activity is visible but remains unlabelled. Controlled known-frequency/timing assertions executed separately.

## Author substantive revision 2 — beginner accessibility and figure readability
Identified major clarity risks: scales mistaken for Hz, insufficient edge context, long colourbar labels overlapped between panels. Revision: fs-normalised conversion example and asserts, conservative common edge mask with worked milliseconds, two-line shorter colourbar labels and detailed normalisation text. Recheck: regenerated figures viewed; labels readable, shaded edges clear, full shared time axis visible. Parameter exercise prints 64→32 maximum scale and8→4ms margin. This is an author review/revision, not independent G/H/J or peer review.

## Executed author evidence
Both valid nbformat4 notebooks executed **in separate fresh Python processes** by reading/executing code cells sequentially in source order, isolated global namespace, Agg backend, cwd Week08. Final lecturer run0.918s; final student run0.824s including figure save. NumPy2.3.5, SciPy1.17.0, PyWavelets1.8.0, Matplotlib3.10.8, Python3.12.14. Full kernel startup is not included; fresh Jupyter-kernel execution remains NOT COMPLETED due known environment socket restriction, so no kernel-level/independent F approval is claimed.

Outputs in both runs:
```text
Known-tone peak99.69Hz; burst peak0.5495s
Paderborn KAt Bearing DataCenter teaching subset; paderborn_healthy
Native unit: native amplitude
Window start in source(s):3.594953125; nominal fs:64000
Scales range8..64; common margin8ms
New maximum scale32; common margin4ms
Array shape(40,4096)
```
Checks passed: returned frequency equals target, frequency2scale/scale2frequency round-trip, 100Hz reference peak within12Hz, known300Hz burst time within20ms of0.55s, real data finite/one-dimensional/measured, fixture fs/start/excerpt exact match within numeric tolerance, scales>=8 for measured core, edge-excluded interior nonempty. Controlled grid minimum scale5 avoids tiny scales in the documented example. Figures1/2 saved and measured comparison visually inspected after label revision.

No assertions claim recovery of absolute physical vibration amplitude, event cause or exact bandwidth-independent transient time. Dataset calibration unverified; current metadata abbreviates unit to native amplitude, central manifest retains qualification.

## Remaining release gates
Independent F execution including notebook/kernel environment; D/G/C/J/I/H/K specialist checks; two substantive independent review-and-revision cycles; lesson scoring; actual student timing/pilot. No scores or peer approvals invented. RAM not measured; core arrays64×4096 complex values plus small reference/plot arrays fit ordinary student resources. Field diagnostic validity is outside this lesson and cannot be established by the test rig or reference assertions.

## Revision cycle 1 — independent C integration findings
Lead corrected central dependency setup (W7), provenance of the newly prepared STFT comparator (W8), and actual ownership of density versus amplitude-response decibel scaffolding (W9). These changes preserve one investigation and avoid implying prior coverage that did not occur. Recheck pending.

## Revision cycle — H student diagnostic response
Added explicit supplied-check guidance and unit table (W6), explained the deliberate PSD→STFT-magnitude/CWT-magnitude representation change (W8), and identified the raw gain/offset overlay as context rather than a timing display (W11). These changes address exact student interpretation risks without adding algorithms or class time. H recheck requested.

## Substantive teaching revision — J pass 1
Core: run the supplied transforms, convert one scale/frequency setting and annotate one interior region plus an edge limitation. There are two figure groups (reference, then the same-excerpt comparison), not three separate investigations. At practical minute 20 require provenance plus a valid same-window comparison before narrowing the frequency range. Transform internals/reference assertions are supplied checks; the minimum product is one annotated comparison and a method/edge caveat.
This changes required student work and stop rules, not contact minutes or verification assertions. J must inspect the actual revised plan/notes/notebook before closing overload findings.

## Student diagnostic revision — H pass 1
When 1–2kHz is excluded, the largest scale and common edge margin decrease because the requested analysis band narrowed. This does not improve the omitted frequencies or establish that they were absent.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 18, 12, 13, 10, 10, 8), total=90/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
