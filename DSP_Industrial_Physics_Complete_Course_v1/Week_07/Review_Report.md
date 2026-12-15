# Week 7 author review record
B07 v0.2; read approved AUTHOR_BRIEF and canonical mapping/boundaries. Eight files drafted with A–J index, exactly120min,3outcomes/primaryCLO2/3/4, seven rubric questions with real numerical stimuli. STFT only; no FFT re-teaching/CWT/filter design. Two-window comparison is one primary investigation. No run-up invented in valve data. Source release and SciPy documentation inspected15October2026; spectrogram legacy status explicitly disclosed.

Author execution completed below. No independent specialist approval, final score or actual student-comprehension claim. Remaining gates: independent execution, two substantive reviewer/revision passes, source/editorial checks and real-student time pilot. Dataset licence/provenance verified centrally, not redownloaded by author. Calibration missing is disclosed; noPa/SPL/fault claim. Status REVIEW REQUIRED.

## Actual author execution evidence
Each notebook executed all code cells in order in a separate fresh Python subprocess, Agg backend, from Week_07; Python3.12.14,NumPy2.3.5,SciPy1.17.0. Lecturer exit0,1.271s; Student exit0,1.446s. No stderr or cell failures. MIMII160000 samples at16kHz loaded measured=true; no pressure units assumed. Synthetic chirp ridge max error3.6375Hz<15Hz assertion passed. Short-window1249 frames; long-window155; all dimension and centre-time assertions passed. These are actual fresh-process code-cell runs, not Jupyter kernel execution (platform sockets blocked centrally). Independent verifier still required.

Author visually inspected generated comparison: repeated broadband stripes and diffuse low-frequency content visible; no promised run-up or fault assigned. Shared colour range tightened from−100…−20 to−100…−60dB to improve contrast after rendering; same bounds retained for both panels and clipping labels updated. This is an author display revision, not a counted specialist review pass.

## Revision cycle 1 — independent C integration findings
Lead corrected central dependency setup (W7), provenance of the newly prepared STFT comparator (W8), and actual ownership of density versus amplitude-response decibel scaffolding (W9). These changes preserve one investigation and avoid implying prior coverage that did not occur. Recheck pending.

## Student diagnostic revision — H pass 1
Before interpreting centre times, sketch the 128 ms frame support (roughly ±64 ms around its centre for this convention). Identify a colour-clipped region: equal plotted colour may conceal different densities outside the display limits.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 19, 13, 14, 10, 10, 9), total=94/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
