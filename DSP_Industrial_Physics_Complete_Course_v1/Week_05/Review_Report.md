# Week 5 author review — v0.2

Status: AUTHOR CODE EXECUTED; NOTEBOOK KERNEL AND SPECIALIST REVIEW PENDING.
Canonical master v0.2; AUTHOR_BRIEF v0.2; remaining mapping documents v0.1. No peer approvals or quality scores claimed.

## Execution evidence
Fresh nbclient kernel execution was attempted but the kernel died before replying to kernel_info, with restricted local network interface discovery / Operation not permitted. This is an environment blocker, not a passed notebook-kernel test. As a fallback, each notebook's code cells were concatenated in original order and executed in separate fresh Python subprocesses with Agg plotting, from Week_05. Both passed all assertions and loaded the measured subset. Text logs are retained. Plot commands ran but were not visually reviewed here.

- Lecturer: all code cells passed in fresh subprocess, 0.605 s wall time.
- Student: all code cells passed in fresh subprocess, 0.634 s wall time.

Python 3.12.14; NumPy 2.3.5; SciPy 1.17.0; Matplotlib 3.10.8. Host timings are not student-machine benchmarks.

## Numerical and scientific self-checks
Exact known response [0,1,1,1,0,0], impulse identity, linear combination, full/valid lengths, valid causal slice, isolated-pulse centroid, M=9 peak attenuation, and constant-input startup all passed. Real data loaded as finite 1-D native-unit measurements; no acceleration or fault claim made. Source retrieval is documented centrally, not repeated or falsely claimed by this author.

## Substantive author revisions
1. Replaced naive peak-index delay interpretation with centroid of an isolated positive pulse. Plateau argmax is explicitly shown to be misleading in theory, notebook and Q4. Delay is not asserted for every arbitrary waveform peak.
2. Replaced unspecified measured trace with verified Paderborn K001 file provenance, nominal 64 kHz timing caveat, native-unit limitation and CC BY-NC attribution. All code cells then executed against the real strict loader. These are author corrections, not two independent specialist passes.

## Open gates
Independent F fresh-kernel execution (blocked here), visual plot review, D/G/C/J/I/H/K specialist reviews, and two substantive external review/revision passes remain required. No production approval, score or actual student-comprehension evidence is claimed. Absolute calibration remains unavailable; lesson guards the limitation. Classroom time is exactly 120 in the plan; feasibility still needs review/pilot.

## Anticipated student comprehension diagnostics for H
Five likely questions: Is h a recording or a model? Why does full output contain extra samples? Why does valid start at n=2? Why does smaller peak not prove smaller impact? What if the preceding input was not zero?
Three misconceptions: smoothing means accuracy; same means causal; centroid delay equals every peak delay.
Two difficult parts: n−k indexing and correctly timestamping cropped outputs.
Suggested improvements embedded: hand-sized voltage example before real data; explicit incomplete-history shading; predict before parameter change.
Short check: calculate y[2], mark its endpoint time, and give one condition invalidating an LTI model. Achievability judgement: plausible within 120 minutes with prepared environment and one parameter change; diagnostic only, not student-tested mastery.

## Revision cycle 1 — lead response to independent C findings C1-05
15 October 2026: corrected source/setup/ownership wording as applicable. W03 statistical error model is now explicitly lecturer enrichment after W04 and outside core W03 assessment. W04 both notebooks now overlay 20/100ms outputs at their own valid end times, so temporal spreading can be interpreted rather than inferred from maxima. Independent recheck pending; this entry records actions, not an approval.

## Revision cycle 2 — C recheck consistency corrections
Lead aligned timed W03 mathematics with the enrichment exclusion, W04 plot count with the added overlay, and W05 handoff with constant FIR versus frequency-dependent IIR delay. Recheck against actual revised files requested.

## Substantive teaching revision — J pass 1
The centroid computation is supplied validation code. Students interpret one response delay and one boundary effect; they do not derive or reproduce weighted-centroid code.
This changes required student work and stop rules, not contact minutes or verification assertions. J must inspect the actual revised plan/notes/notebook before closing overload findings.

## Student diagnostic revision — H pass 1
The next supplied calculation asks for the geometric weighted centre of an isolated positive response, not a general formula for peak delay. Write fs_reference and fs_measured beside the two millisecond values: equal sample shifts need not mean equal physical delays.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 18, 14, 13, 10, 10, 9), total=93/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
