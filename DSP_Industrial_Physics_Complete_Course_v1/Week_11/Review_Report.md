# W11 review status — development v0.2
Author B11 read approved AUTHOR_BRIEF, REVIEW_PROTOCOL and canonical five documents. Eight required artefacts supplied. No change to shared topic structure. Exact 120-minute plan; three outcomes and primary CLO2/3/4; seven assessment-bank questions with answers, actual numerical stimuli and marking criteria.

Author self-check: explicit correlation sign, global-mean rather than per-overlap Pearson convention, matched overlap denominators, bounded search, nonperiodic sign assertion, zero-variance rejection, finite zero-filled shift, original units and constructed-copy labelling. No claim of actual microphone delay, propagation speed or fault diagnosis. Numerical illustrative assessment stimulus is marked as illustrative rather than fabricated execution output.

Author execution evidence will be appended after running both notebooks in fresh Python processes. TCP and IPC socket restrictions reported centrally prevent a normal fresh Jupyter kernel; process execution is not kernel verification. Independent verifier and specialist two-pass reviews are pending. No peer pass, quality score or production readiness is claimed here. Classroom timing and student comprehension require a teaching pilot.

## Author execution completed
Both notebooks executed successfully in separate fresh Python processes, sequential code cells, from Week_11. Student 1.37 s; lecturer 1.42 s; no stderr warnings. Exact file hashes/stdout in author_execution.json. Known nonperiodic reference recovered −17; measured-copy lag −64, y delay +4 ms; maximum score 0.999999999998; zero-lag score −0.03591; inadequate ±32 bound selected −16 and explicitly excluded truth. Constant-input rejection and score-bound assertions passed.
Environment: Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8. Author_Figure_1.png and Author_Figure_2.png were rendered with Agg and visually inspected: labels/legends readable, no clipping; offset in raw traces is intentional. These are author checks, not independent code approval or fresh Jupyter kernel evidence.

## Specialist revision — D/I pass 1
Clarified selected dataset identity and W12→W13 transfer, explicitly labelled W11 illustrative score-table stimulus, qualified Welch integral as an estimate under processing conventions, and distinguished FIR finite support length from every tap being nonzero, as applicable. Numerical algorithms unchanged; independent second-pass recheck requested.

## Revision cycle — H student diagnostic response
Added explicit supplied-check guidance and unit table (W6), explained the deliberate PSD→STFT-magnitude/CWT-magnitude representation change (W8), and identified the raw gain/offset overlay as context rather than a timing display (W11). These changes address exact student interpretation risks without adding algorithms or class time. H recheck requested.

## Substantive teaching revision — J pass 1
The custom overlap-normalisation loop is supplied instrument code, not a programming exercise. Students run the known-delay test and interpret sign, search-bound failure and limitations; they need not reproduce or trace the loop.
This changes required student work and stop rules, not contact minutes or verification assertions. J must inspect the actual revised plan/notes/notebook before closing overload findings.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 18, 13, 13, 10, 10, 9), total=92/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
