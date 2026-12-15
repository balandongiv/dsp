# Week 13 — Author review record
Status: DRAFT EXECUTED; independent specialist review and two substantive passes remain required. No release score claimed.
Read AUTHOR_BRIEF/REVIEW_PROTOCOL and canonical five documents (development v0.2 where updated; Phase 1 v0.1 boundaries/map retained). Lead instruction limits primary lesson to two features and recording-separated evaluation; no scope modification requested.

## Self-check and actual execution
All eight requested files exist. Exact time 15+25+20+35+20+5=120; three outcomes and primary CLO2–4. Three application examples include one measured research case and two explicitly proposed scenarios. Elective mapping does not invent fixed prerequisites. Equations state units, assumptions, examples and limitations. Seven questions have real numerical stimuli, answers, marks and types.
Both notebook code bodies executed in separate fresh Python subprocesses, cwd Week_13, MPLBACKEND=Agg, exit 0; evidence author_execution.json contains complete stdout/stderr and elapsed seconds. Controlled tests verify median/MAD, strict threshold rule and zero-MAD rejection. This author execution is not the independent F review or a fresh isolated dependency installation. Numerical observations: q=6 after calibration counts [7,5,0]; held-out normal 0/16, three KA01 records 16/16 each; exploratory q=3 gives 4/16 normal flags. Data are actually loaded through the shared helper; no download or synthetic fallback is performed here.

## Findings addressed before handoff
- Major methodological risk: random window splits would leak within-record structure. Fit/calibration/test assigned entire different recordings, while acknowledging same-apparatus/specimen confounding.
- Major interpretation risk: 0/16 might imply independent deployment validation. Notes, code, plot title and answers explicitly restrict claims to one normal rig run and dependent windows.
- Major mathematics risk: zero MAD and zero RMS cause arbitrary values. Code rejects both; controlled zero-MAD test executes.
- Minor metadata ambiguity: some inherited authenticity strings say healthy for KA01. Lesson reads explicit condition and notes inconsistency; E/coordinator should correct shared metadata, which author does not own.
- Overlap prevention: W4 descriptors retrieved briefly; no trend/ML/denoising introduced. W14 handoff is physical-information retention.

## Open checks for independent reviewers
Author_Plot.png visually inspected: axes, units, threshold and legends readable; separate recording indices prevent a false continuous trend. Independent reviewer should recheck plots; substantiate expected-runtime suitability on a teaching laptop; execute both notebooks independently and confirm dependencies/versions. Shared data licence/download verification belongs to E and is referenced, not independently claimed by this author. Review raw/native-unit consistency and calibrated field-transfer caveat. Student simulator must test baseline/threshold/test distinction and raw-MAD interpretation; actual classroom feasibility is not empirically established. Two full specialist passes and lead quality gate still outstanding.

## Revision cycle 1 — provenance correction
Author identified inherited healthy-state text in the three KA01 JSON records. Lead corrected authenticity to artificially damaged test-rig bearing state, consistent with operating condition and original member filenames. NPZ values/hashes were not changed; this does not create independent-machine validation.

## Student diagnostic revision — H pass 1
Data-role diagram: fit healthy1 → calibrate candidate q on healthy2 → freeze q → evaluate healthy3 and damaged recordings. Hand score retrieval: per-feature deviations [2,5] raw MAD units give maximum score5; the max is not the sum and does not identify which physical fault caused it.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 19, 13, 14, 10, 10, 8), total=93/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
