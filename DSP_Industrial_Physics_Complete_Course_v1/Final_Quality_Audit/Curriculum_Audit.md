# Final curriculum audit — v1.0,15October2026
## Decision
Content development, dataset preparation, specialist review/revision and final audit are complete for all 14weeks. Status: **REVIEWED TEACHING-PILOT CANDIDATE — LOCAL DEPLOYMENT CHECK REQUIRED**. This is not an unconditional production-ready Jupyter release. Read Outstanding_Issues.md for exact operational/pilot limits.

|Requested gate|Actual evidence/result|
|---|---|
|Four CLOs only|Exact baselineCLO1–4; eachweek3observableoutcomes and3primaryCLOs; I bothpasses confirmalignment|
|Fourteen topics/order|All retained; scope refinementsapproved beforeauthors; actual map synchronised|
|120 minutes/week|Sixcontiguous0→120blocks/week; total1680min=28 hours includingPython; J actualarithmetic verifies|
|Undergraduate mathematics|Equationcards/symbols/units/assumptions/examples/errors; essential/supporting/enrichment; G2passesclosed|
|IndustrialPhysics relevance|Oneprimary/week; ≥3classified backgroundapplications; sensors/units/conditions/corroborationlimits; D2passesclosed|
|Six elective context|≥2meaningful conditional links/week; prerequisites-if-taught/complement/overlap distinguished; no assumedfixedorder|
|Coherent progression/overlap|C2passesall 14actualfiles; allsevenhighriskpairsadvance distinctdecisions|
|Authentic data|13 preparedfiles:6Paderborn,6MIMII,1UCI7dayCSV; officialsource retrieval/parsing,provenance/licences/hashes,source-arraycomparisons|
|Controlledreferences|Explicitlylabelled and justified; addednoise/delay/quantisation never presented as original measuredtruth|
|Python implementation|28 notebooks;162codecells independently executed freshprocess; finalexactsourcehashesmatch; correctunits/scaling/lag/filter/conventions|
|Reference verification|12numericalreference tests+6actualhelper edge tests pass; outputfigures inspected perweek|
|Review/revision|C,D,F,G,H,I,J,K bothpasses record actual findings/actions/rechecks; noauthor self-test substitutesforpeerexecution|
|Student diagnostic|Perweek5questions,3misconceptions,2exactdifficultparts,improvements,check/answer,timejudgement; H2passesclosed|
|Assessment|7questionseachweek=98items withanswers/markguidance; actual/illustrative stimuli labelled; core formative selection fitsclass|
|Qualityweights|Requested7criteria/maxweights; lead totals90–95,all≥85; scoresdonotwaiveoperationalgates|
|Unresolvedcritical/majorcontentissues|Noneidentifiedafteractualclosures; remaining deployment/empirical limits stated rather than markedpassed|

## Important revision decisions
W4's second local-RMS window now has its own aligned overlay. W6endpoint/reference machinery is supplied; one record-duration change is core. W8same-excerptSTFTmagnitude is distinguished from W7audioPSD and CWTnormalisation. W12keeps missingmeasurements versus absenttimestamps distinct and retains coverage. W13fixedfile roles/rawMADscreen are clear. W14transfers fixed-reference discipline with a different optional criterion and accepts a justified no-smoothing conclusion. Joverload findingsW6/W12/W14 were closed only after student-facing core/supplied priorities and checkpoints changed.

## Execution independence and limits
Weekly authors self-tested, then separate F executed all 28 notebooks and checked figures/conventions. The lead reran final frozen sources after editorial revisions; F independently audited their 28 hashes/statuses. E/K worker reuse is disclosed; lead independently rebuilt6-records in staging and D checked duration metadata. Both TCP/IPC kernel startup failed before teaching cells due environment permissions. Fresh-process IPython cell execution is genuine but does not certify Jupyter transport or a clean-machine install.

## Review navigation
C integration; D physicalapplications; F code; G mathematics; H learnerdiagnostic; I alignment; J time/design; K sources/reproducibility. Each has Pass_1 andPass_2reports underthisdirectory. Read per-weekReview_Report.md for authorchecks,actualrevisions andfinaldisposition. HistoricalPhase 1 files are explicitlyretained under00_Curriculum/History and shouldnotbe interpretedas currentapprovalstate.
