# Week14 development evidence
Author B14; canonical development contract v0.2 read. Eight requested files supplied, A–J indexed, three primary CLOs2/3/4, one primary measured investigation, exact120minutes10+15+15+40+30+10. One new method median3/7 compared with supplied W9 FIR101/3500Hz, no new design or algorithm catalogue. No peer approval or numerical quality score claimed.

## Author checks and limitations
Actual measured subset loaded; metadata read from prepared/paderborn_healthy.json. Author did not independently redownload archive. No absolute acceleration conversion; preserved original not physically noise-free. Chosen contamination is synthetic addition to authentic measurement. Numerical pilot shows smoothing worsens original-relative error for this objective. Controlled useful impulse median-erasure and FIR-delay assertions added. Fixed peak criterion not retuned; not fault classification. Tables use common interior excluding FIR unsupported endpoints.

Fresh-process execution evidence recorded below after running both notebooks. Jupyter transport may be blocked; IPython cell execution in an isolated Python process validates code, not Jupyter transport. Independent verifier plus D/G/C/H/I/J/K role reviews and two substantive pass/revision cycles remain release gates; diagnostic student simulation is not observed student learning.

## Actual author execution — 15 October2026
Both notebooks executed independently of each other in fresh Python processes, all code cells PASS: lecturer .977s/156.36MiB peak RSS; student .986s/156.50MiB. Mode: IPython cell execution, no Jupyter transport. Evidence: Code_Validation/fresh_process/Week_14_Lecturer.json and Week_14_Student.json plus executed notebooks/figures. Source notebook hashes retained there. No stderr reported. Environment matches shared Python3.12.14,NumPy2.3.5,SciPy1.17.0,Matplotlib3.10.8; independent verifier confirms final version manifest.

Actual results checked against written expectations: original reference peak score10.350663; contaminated13.373121; FIR2.906609;median3 5.387809;median7 4.135712. Frozen threshold8 flags original/contaminated but no processed variant. This is preservation failure against an illustrative rule, not a detection-accuracy result. Global retention FIR .280814,median3 .520528,median7 .399560. Local timing shifts93.75µs,15.625µs,859.375µs respectively; local argmax may correspond to a different excursion, explicitly not propagation-time ground truth. Useful controlled impulse median outputs identically zero; FIR peak550and amplitude .1093973905.

Author inspected generated measured/RMSE figure: readable units/axes, original/contaminated largely overlap around chosen reference excursion, processed peaks attenuated, bar chart agrees with table. Two student versions are runnable without interpretation answers; lecturer reveal includes actual values and troubleshooting. No specialist review gates closed by this self-check.

## Revision cycle 1 — G mathematics/implementation consistency
Clarified the W10 recurrence example input as a full unit impulse (including x[1]=0), and aligned W14 erased-event timing language with the actual undefined output. No numerical method changed. Independent recheck requested.

## Substantive teaching revision — J pass 1
Core decision metrics are reference-relative RMSE and local useful-excursion retention. Timing, global peak, output RMS, score and frozen flag are supplied diagnostic columns/supporting discussion, not seven equal student targets. Keep the short useful-impulse-erasure verification essential. At practical minute 28 require the common-interior table/plot and a two-metric interpretation; stop extra exploration if missing. Compare median 3 versus 7 only, then write the 100-word decision memo. If delayed, defer detailed global-metric and threshold discussion within the same 120-minute class, preserving the physical decision and reference limitation.
This changes required student work and stop rules, not contact minutes or verification assertions. J must inspect the actual revised plan/notes/notebook before closing overload findings.

## Student diagnostic revision — H pass 1
Read the decision table in this order: reference-relative RMSE, then local useful-excursion retention (timing as supporting context), then the unchanged flag only as optional downstream evidence. No single number selects a method for every physical objective.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Integration revision — C pass 1
Clarified that W14 optional peak/std criterion8 transfers the fixed-reference principle rather than reproducing W13 two-feature MAD screen6. This avoids a false identical-pipeline claim; no algorithm changed.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 19, 13, 14, 10, 10, 8), total=93/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
