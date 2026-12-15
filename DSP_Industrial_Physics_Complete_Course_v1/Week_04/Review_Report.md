# Week04 author self-check — v0.2
Author B4. Source contract and five canonical documents read. Eight requested files authored; A–J index supplied; exactly120-minute allocation 15+25+20+35+20+5; three primary CLOs 1,3,4. Scope excludes FFT, correlation, trend modelling and threshold detection.

## Author verification status
Controlled numerical assertions embedded for DC/RMS/SD identity, ddof distinction and local-window boundaries. Both lecturer and student notebook code-cell sequences executed successfully in separate fresh Python processes using Agg: 1.714 s and 1.636 s. Jupyter fresh-kernel launch was attempted using TCP and IPC; both blocked by environment socket permissions, so a fresh Jupyter-kernel execution is NOT claimed. See *_author_execution.txt. No independent approval or score claimed. Readable plotting uses metadata units and no silent synthetic fallback.

## Findings for specialist review
- Dataset exact metadata/licence/download evidence is now supplied centrally in prepared/paderborn_healthy.json; notebooks explicitly expose provenance and unit, require measured=True. This must be resolved before release.
- Primary example follows actual central dataset, and industrial vibration/solar/acoustic scenarios are explicitly educational transfers rather than documented deployment claims.
- N−1 sample variance is supporting only; core finite-record SD uses N. Rolling RMS window times are ends and use complete support only.
- Runtime and numerical reference assertions passed; real plot inspection found long unit labels clipping, corrected by wrapping labels and rerun. Reviewer should check that fixed 20/100 ms windows suit supplied sample rate and duration.
- Two substantive independent review/revision passes, student simulation and quality scoring remain central release gates, not self-approved here.

## Author revision 1 evidence
Replaced generic dataset uncertainty with exact Paderborn provenance, original file/channel, nominal timing caveat and licence. Kept amplitude explicitly uncalibrated. Executed both code sequences and checked all embedded assertions. Plot QA corrected vertical label clipping. This is author revision, not either required independent peer-review pass. No quality score assigned.

## Revision cycle 1 — lead response to independent C findings C1-02/04
15 October 2026: corrected source/setup/ownership wording as applicable. W03 statistical error model is now explicitly lecturer enrichment after W04 and outside core W03 assessment. W04 both notebooks now overlay 20/100ms outputs at their own valid end times, so temporal spreading can be interpreted rather than inferred from maxima. Independent recheck pending; this entry records actions, not an approval.

## Revision cycle 2 — C recheck consistency corrections
Lead aligned timed W03 mathematics with the enrichment exclusion, W04 plot count with the added overlay, and W05 handoff with constant FIR versus frequency-dependent IIR delay. Recheck against actual revised files requested.

## Student diagnostic revision — H pass 1
On the existing overlay, mark one 20 ms support ending at a chosen timestamp: its output describes the entire trailing support, not the endpoint alone. Longer support changes spreading. Sample-SD ddof=1 is recognition only here.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 19, 14, 14, 10, 10, 9), total=95/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
