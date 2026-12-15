# Week10 author code verification

Fresh-process code execution passed for both notebooks; notebook kernel execution remains blocked centrally by sandbox networking. These are not independent peer approvals.

- Lecturer: 1.306s, all assertions passed.
- Student: 1.440s, all assertions passed.

Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8. Host-specific timing, not a hardware deployment benchmark.

## Actual numerical evidence
Baseline order 6, Wn=2236.5609513204154 Hz, three SOS; max pole radius 0.9451286938275922. Dense frequency grid includes exact 2000/5000 Hz edges: pass loss 1.000000000000056 dB (floating tolerance 1e-5), stop attenuation 42.77839143762896 dB. FIR comparator pass loss 0.0018210820935914659 dB, stop attenuation 54.69123691884481 dB. IIR passband group delay 0.2738377807–0.4551473160 ms; FIR 0.78125 ms. Known pulse maximum indices input640/IIR660/FIR690: these are this pulse's peaks, not universal delay constants.

Modified stop target 50 dB gives order7, Wn2201.151023 Hz and actual stop attenuation50.885934 dB. Modified timing is explicitly not automatically approved.

Assertions: actual pole radius; pass/stop response including exact edges; causal prefix; finite outputs; decayed impulse tail below1e-12; DC impulse sum unity; FIR magnitude comparator; baseline passband delay target. Both student and lecturer cell sequences ran in separate Python subprocesses, with Agg plots. Fresh notebook kernel execution remains blocked centrally; no kernel completion claimed. Original online download is centrally evidenced, not author-repeated.

## Author revision and review gates
Revision1: replaced the coarse-grid preliminary stop result42.79dB with exact-edge checked42.78dB; added exact pass/stop edges to numerical checks. Revision2: clarified that 2ms is a passband group-delay target, not a universal transient latency or sufficient startup exclusion; known pulse peak is checked separately. These are author corrections, not independent specialist passes.

Open: independent code/visual validation, D/G/C/J/I/H/K specialist review, and two substantive external review/revision passes. No approval score fabricated. Status AUTHOR DRAFT CODE EXECUTED; SPECIALIST REVIEW PENDING. Nominal sample timing and uncalibrated native amplitude are explicit limitations.

## Student comprehension diagnostics for independent H
Five likely questions: What makes IIR recursive? Why three SOS for order6? Why is Wn not2000Hz? Can a stable filter ring? Why can offline filtering not be used for immediate control?
Three likely misconceptions: lower order is always better; stable means distortion-free; one peak shift is the delay of all waveforms.
Two difficult parts: pole radius as a supplied stability criterion without algebra; group delay as frequency-dependent timing rather than universal onset shift.
Improvements embedded: one hand recurrence example; fixed W9 comparator; plot delay only in passband; explicit synthetic pulse and measured trace labels.
Comprehension check: explain a1 feedback sign, interpret42.78dB, and identify one reason to retain raw data. Teaching-time judgement: plausible120minutes with preloaded data and a single50dB parameter change, pending student pilot; simulator feedback is diagnostic, not proof of mastery.

## Revision cycle 1 — G mathematics/implementation consistency
Clarified the W10 recurrence example input as a full unit impulse (including x[1]=0), and aligned W14 erased-event timing language with the actual undefined output. No numerical method changed. Independent recheck requested.

## Substantive teaching revision — J pass 1
Pole extraction, phase unwrap/gradient and dense response assertions are supplied diagnostics. Students are not required to implement or trace these internals. Core output: a compliance table plus one phase/timing statement for the same specification; do not introduce a second IIR family.
This changes required student work and stop rules, not contact minutes or verification assertions. J must inspect the actual revised plan/notes/notebook before closing overload findings.

## Student diagnostic revision — H pass 1
After a changed stopband requirement, the correct interim conclusion is: changed design not yet accepted; delay and transient checks pending. Magnitude compliance alone is insufficient. Pole products, unwrap and gradient are supplied diagnostic internals.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 19, 13, 14, 10, 10, 8), total=93/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
