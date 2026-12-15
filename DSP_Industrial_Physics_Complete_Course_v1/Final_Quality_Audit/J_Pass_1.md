# J — Independent teaching design review, pass 1

Reviewer J; actual lesson plans, lecturer notes and student notebook sources inspected. Canonical REVIEW_PROTOCOL, AUTHOR_BRIEF, COURSE_MASTER and approved scope/time map used. This is diagnostic feasibility review, not classroom timing observation or code-execution approval.

## Evidence and contact-time arithmetic

Every week has six contiguous blocks ending at120minutes. W6/W8=10+25+15+40+25+5; W14=10+15+15+40+30+10; all others=15+25+20+35+20+5. All allocations include student Python and interpretation; installation/data distribution are staff administration. One primary investigation per week is identifiable; controlled references serve verification/transfer, and background applications are optional. Plans specify lecturer/student actions, physical/theoretical context, outputs, questions, misconceptions and evidence; retrieval/exit blocks correctly introduce no new equation. Minor absence of a separately labelled misconception in a few exit cells does not constitute a missing teaching block.

## Week-by-week findings

| Week | Severity/status | New-concept load and evidence | Required action / preservation |

|---|---|---|---|

| 01 | Acceptable | Low: measurement chain, units, time axis; 35-minute notebook explicitly allocates 8/7/10/10 minutes. | Keep the six-value reference inside the guided time; preserve optional calibration status. |

| 02 | Acceptable | Moderate: alias ambiguity plus supplied safe reduction; no digital-filter design is taught. | Keep resample_poly as a supplied operation and use one tone parameter change, not a rate sweep. |

| 03 | Minor improvement | Moderate: bin convention, saturation, range/step decision plus a second measured transfer. | Lesson_Plan 60–95 and Student_Notebook cells9–10: cap measured transfer at5minutes inside the existing15-minute parameter/transfer allocation; make the primary output the PV range/step table. No second written case. |

| 04 | Acceptable | Moderate: mean/raw versus centred RMS, SD, crest and trailing support; small reference and one record. | Existing omit-sample-SD fallback is sound; keep sample-SD inference supporting, not another assessed derivation. |

| 05 | Minor improvement | Moderate: LTI, causal convolution, valid/full modes, centroid versus first maximum. | Student_Notebook cell9: mark centroid code as supplied validation; students need report one delay and boundary explanation, not derive weighted-centroid code. |

| 06 | Major problem | High: complex magnitude, leakage, one-sided endpoint conventions, coherent gain, Welch density and two parameter changes are all introduced in one week. | Lesson_Plan35–50/50–90; Student_Notebook cells4–5/9–10; Lecturer_Notes workflow: explicitly mark DC/Nyquist/odd-N/density-integral assertions as run-only supporting verification. Retain student calculation of fs/N, known-tone amplitude/units and one duration change as core. Supply the second Welch-segment comparison as an interpreted table or stretch task within40minutes; add a midpoint stop checkpoint and minimum deliverable. Do not remove amplitude-versus-PSD distinction. |

| 07 | Acceptable | Moderate: STFT window/hop distinction, PSD log display, two window views; known chirp is a five-minute check. | Keep dB conversion supplied, not a logarithm derivation; frame one 20ms timing question. |

| 08 | Minor improvement | High but bounded: one CWT, supplied STFT fixture, conservative edges;40minutes includes15/15/10. | Lesson_Plan50–90 says three figures although notebook has two figure groups (reference plus three-panel measured comparison). Correct count; make conversion plus one interior annotated region the minimum student product. Keep transform/assertion machinery supplied and add a20-minute checkpoint before parameter narrowing. |

| 09 | Acceptable | Moderate: FIR specification, delay, causal boundaries and a single tap-count comparison. | Keep controlled two-tone complex-ratio verification supplied, not a student derivation; no need to interpret every test line. |

| 10 | Minor improvement | High but scaffolded: feedback, SOS, supporting poles, group delay and FIR comparison. | Lesson_Plan60–95/Student_Notebook cells3/5: explicitly identify polynomial/pole extraction, unwrap/gradient and dense response assertions as supplied diagnostics. Student output is compliance table plus one phase/timing statement; avoid teaching those code internals. |

| 11 | Minor improvement | Moderate: sign, overlap normalisation, constrained lag search and inference limits. | Student_Notebook cell3 contains a substantial custom overlap loop; label it supplied instrument code and state students are not required to reproduce/trace the loop. Use reference lag17 then measured-copy lag64 for signs, not multiple definitions. |

| 12 | Major problem | High: timestamp audit, missing-row versus NaN, coverage, trailing/centred, endpoint slope and ACF all compete for35minutes. | Lesson_Plan40–60/60–95; Student_Notebook cells5/7/9; Lecturer_Notes workflow: make timestamp/coverage decision plus30-versus60minute trailing summary core. Keep ACF as supplied five-minute interpretation only; mark endpoint slope and alternating-array ACF calculation supporting/run-only with no mandatory student calculation. Add a20-minute checkpoint and minimum output (one timestamp/gap finding plus one labelled plot and coverage rule). Protect final7minutes for interpretation rather than another algorithm. |

| 13 | Acceptable | Moderate-to-high: two retrieved descriptors, one MAD screen and file-role discipline; no classifier survey. | Freeze data roles; require only one flag count plus one limitation in the decision. Do not turn six recording prints into six case reports. |

| 14 | Major problem | High: table has RMSE,RMS,global/local retention,timing,score,flag for five candidates plus an impulse test and parameter activity. | Lesson_Plan25–40/40–80/80–110; Student_Notebook cells5–11; Lecturer_Notes interpretation: designate reference-relative RMSE and local useful-excursion retention as two primary decision metrics; retain timing,global peak,flag and RMS as supplied diagnostic columns/supporting discussion rather than seven equal student targets. State a checkpoint after table/plot at practical minute28; one3↔7comparison and100-word memo are core. Keep impulse erasure as essential short verification; defer detailed threshold/global metric discussion if delayed within the same120minutes. |

## Decision and residual uncertainty

REVISION REQUIRED for W6,W12,W14 until core-versus-supplied priorities and stop rules are explicit in both plan/notes and student notebook. This is a preventable cognitive-load risk, not evidence of an observed120-minute overrun. W8 is feasible for a pilot with the stated clarification. No request to expand duration or add a lab. Other weeks are acceptable/conditionally acceptable for timing only; other specialists govern scientific/code release.

The seven-question assessment banks must not all become compulsory contact-time tasks. Existing selected-prompt plans support this, but the lead should make the common assessment-bank convention explicit across all weeks. Empirical timing and real-student comprehension remain untested; record those limitations even after revision.

## Input fingerprints (pass2 compares actual changed sources)

Hashes recorded in J_Pass_1_inputs.json.
