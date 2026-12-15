# Week 3 review record — v0.2
Read canonical v0.1 mapping/boundaries and approved AUTHOR_BRIEF v0.2; master approval v0.2 was recorded after assignment. No topic changes.

## Author pass 1 — scientific model
Major risk identified: ambiguous endpoint and universal half-step claims. Revision: explicit half-open bins, midpoint reconstruction, overload mask and exact endpoint numerical case. Recheck: reference assertion cases passed below, including error-bound violation outside nominal range. This is an author revision, not independent approval.

## Author pass 2 — provenance and accessibility
Major risk identified: earlier acoustic wording did not match centrally chosen Paderborn vibration. Revision: use metadata units, no voltage/Pa/acceleration relabelling; source-specific dataset notes updated. Recheck: actual loader returned measured Paderborn data below. Four-bin worked example and separated overload mask address two expected comprehension difficulties. This is diagnostic author simulation, not actual student evidence or independent H review.

## Execution evidence
Fresh Jupyter-kernel execution attempted with nbclient but kernel died: network-interface/socket operation not permitted in this environment. Therefore **fresh-kernel notebook execution NOT COMPLETED**. F must rerun with a supported transport/environment. As an author fallback all notebook code cells ran sequentially in isolated Python namespaces, including real data and assertions; notebook format checked with nbformat. No code-execution or dataset claims beyond that evidence.

### Lecturer_Notebook.ipynb
All code cells executed sequentially with isolated namespace: 0.197 s.
```text
Reference bin, overload and half-step tests passed
12 bits, 0–40 V: step=9.765625000 mV; overload=50 samples
16 bits, 0–40 V: step=0.610351562 mV; overload=50 samples
12 bits, 0–50 V: step=12.207031250 mV; overload=0 samples
Step (mV): 78.125 ; overloaded samples: 0
Provenance: Paderborn KAt Bearing DataCenter teaching subset; paderborn_healthy; attributed teaching excerpt
Rate (Hz): 64000.0 ; amplitude unit: native amplitude (calibration unverified) ; N: 256001
Added ideal step in native units: 0.6776809687904256
```
### Student_Notebook.ipynb
All code cells executed sequentially with isolated namespace: 0.076 s.
```text
Reference bin, overload and half-step tests passed
12 bits, 0–40 V: step=9.765625000 mV; overload=50 samples
16 bits, 0–40 V: step=0.610351562 mV; overload=50 samples
12 bits, 0–50 V: step=12.207031250 mV; overload=0 samples
Step (mV): 78.125 ; overloaded samples: 0
Provenance: Paderborn KAt Bearing DataCenter teaching subset; paderborn_healthy; attributed teaching excerpt
Rate (Hz): 64000.0 ; amplitude unit: native amplitude (calibration unverified) ; N: 256001
Added ideal step in native units: 0.6776809687904256
```
## Environment
Python 3.12.14, NumPy 2.3.5, Matplotlib 3.10.8. Headless Agg plotting. Runtime is code-cell runtime, not kernel start. Memory not instrumented.

## Open gates
Independent F execution; D/G/C/J/I/H/K review, two substantive independent review/revision cycles; weighted score; actual delivery timing. No fabricated specialist approval or release status. Dataset licence/calibration qualifications remain central catalogue responsibilities.

## Revision cycle 1 — lead response to independent C findings C1-02/03
15 October 2026: corrected source/setup/ownership wording as applicable. W03 statistical error model is now explicitly lecturer enrichment after W04 and outside core W03 assessment. W04 both notebooks now overlay 20/100ms outputs at their own valid end times, so temporal spreading can be interpreted rather than inferred from maxima. Independent recheck pending; this entry records actions, not an approval.

## Revision cycle 2 — C recheck consistency corrections
Lead aligned timed W03 mathematics with the enrichment exclusion, W04 plot count with the added overlay, and W05 handoff with constant FIR versus frequency-dependent IIR delay. Recheck against actual revised files requested.

## Substantive teaching revision — J pass 1
Core: complete the PV range/step table and identify overload. Cap the measured requantisation transfer at 5 minutes inside the existing parameter/transfer allocation; it needs no second written case.
This changes required student work and stop rules, not contact minutes or verification assertions. J must inspect the actual revised plan/notes/notebook before closing overload findings.

## Student diagnostic revision — H pass 1
Four-bin midpoint example: 0≤x<1 V → code0 → reconstructed0.5 V in the [0,4) V model. The simulated sine remains present in the zoom; code steps do not establish independent change-detection reliability.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 18, 14, 13, 10, 10, 9), total=93/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
