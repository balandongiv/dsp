# K — Sources, reproducibility and editorial review: pass2

15October2026. Actual revised files re-read, not approval by message alone. K remains independent of weekly authors but previously authored E dataset preparation: self-review limitation from pass1 continues. F independently owns final28notebook code execution. No additional dataset download was necessary.

| Finding | Actual revised evidence inspected / check | Disposition |
|---|---|---|
|K01 stale entrypoint|README now states developmentv0.3, user approval,14weekly packages/28notebooks, navigation and current audit reference; it distinguishes fresh-process code execution from blocked live kernel transport.|CLOSED. Historical Phase1 documents remain recognisable history; current entrypoint no longer denies existing materials.|
|K02 frontend install recipe|Code_Validation/requirements.txt now pins notebook==7.6.3. GETTING_STARTED.md supplies Python3.12/install/`python -m notebook` recipe. Reviewer executed `python -m notebook --version` successfully:7.6.3. Environment.md explicitly retains blocked live sockets and untested isolated clean-machine install.|CLOSED for missing dependency/launcher defect. CLI availability is evidenced; live kernel and isolated full installation are NOT passed by this check.|
|K03 state metadata regression|prepare_paderborn_more.py now explicitly assigns state-dependent authenticity before metadata update. Data_Validation/metadata_regression_rebuild.json reports actual six-record temporary reconstruction, healthy/damaged authenticity and all_arrays_identical_to_delivered=True for all6. Current delivered three KA01 metadata records also remain correctly artificial-damage labelled.|CLOSED. Reviewer re-read corrected branch and staged execution evidence; did not claim an independent full-download rebuild. Existing source-array/hash checks remain applicable because delivered arrays are unchanged.|
|K04 acquisition assumptions/dependencies|Download_Instructions.md now explicitly requires top-level nameDSP_Industrial_Physics, retained hash metadata, course requirements plus01_Datasets/requirements_preparation.txt and systemlibarchive. Preparation requirements pin libarchive-c5.3. Complete wrapper clean rebuild remains explicitly NOT EXECUTED.|CLOSED as a documented bounded limitation. Rename portability and whole-wrapper clean acquisition are not claimed verified capabilities. Students use prepared offline files and need no extraction dependency.|
|K05 W13 rawMAD/source attribution|Week_13/Theory_and_Equations.md now links official SciPy median_abs_deviation definition, distinguishes normal scaling, and expressly labels max-score/q3/4/6/calibration policy course-authored rather than an industrial standard.|CLOSED. Citation supports terminology/implementation, not invented industrial validation.|
|K06 calibrated/native notation|COURSE_MASTER common notation now permits supported calibrated physical units or explicitly uncalibrated native/digital amplitude.00_Curriculum/Course_Master.md matches exactly.|CLOSED. Reconciles introductory convention with actual required measurements.|

## Final verification and per-week disposition

Rechecked all13prepared SHA256 values against current JSON, and all3damaged-file authenticity fields: PASS. Prior source-array comparisons in K_Source_Recheck.json remain applicable; no measurement arrays were edited to close these findings. Current catalogue preserves dataset-specific licences and limits. K does not infer physical calibration from successful file hashing.

| Weeks | Pass2 actual recheck and remaining boundary | K disposition |
|---|---|---|
|1–4|Common launch dependency/entrypoint correction applies to actual existing setups; calibrated hypothetical references remain distinct from native measured values. All required prepared-file hashes intact.|No open K major; acceptable for pilot subject to local runtime check.|
|5–6|Source semantics remain finite-convolution/FFT-density, with no newly introduced deployment claim; shared notation fixed and source data unchanged.|No open K major.|
|7–8|MIMII full-scale/scalogram native-unit distinctions and mixed-background provenance remain; current documentation versus pinned execution versions remain distinguished.|No open K major; no dB SPL or pseudo-frequency diagnostic truth implied.|
|9–10|Existing educational filter specification remains a classroom requirement on measured research data, not an industrial diagnostic standard; common launch fix supplies frontend.|No open K major.|
|11–12|Constructed64sample alignment remains explicitly injected; household kW interval/timezone/gap facts remain unchanged and hash-verified.|No open K major; actual propagation/industrial plant/PV claims remain unsupported and excluded.|
|13|Corrected metadata generation prevents healthy-state regression. Revised rawMAD source and course-authored policy were inspected; original held-out recording limits remain visible.|No open K major.|
|14|Common unit convention fixed; native RMSE reference and useful controlled impulse stay distinct. No physical noise-free truth or denoising SNR claim introduced.|No open K major.|

These grouped rows are the second check of the14individual week dispositions recorded in K_Pass_1, not14new execution passes. The newly corrected issues were shared setup, entrypoint, metadata generation and one source statement; unchanged week-specific primary-source judgements are retained.

## Packaging note and bounded open checks

At this recheck, canonical master/map/CLO/topic-boundary convenience copies were byte-identical; REVIEW_LOG convenience copy still differed while lead was actively consolidating review history. **Lead must synchronise REVIEW_LOG.md and00_Curriculum/Review_Log.md before packaging.** This is a minor final packaging action, not a hidden curriculum defect.

The following are explicitly open deployment checks, not unresolved misstatements or earned passes: fully isolated dependency installation, live Jupyter kernel/transport on classroom machines, complete clean acquisition-wrapper rebuild, and actual student comprehension/120minute timing pilot. Current prepared datasets and code-cell execution can support a teaching pilot while these limits remain visible. K provides no blanket claim of production deployment readiness or proven industrial fault diagnosis.

**K outcome:** pass1 K01–K06 resolved within their stated scope; no open critical/major K source/editorial issue. Source/reproducibility materials acceptable for READY FOR TEACHING PILOT once lead completes final review-log copy sync and integrates other specialist gates. Full clean acquisition and live Jupyter remain NOT EXECUTED/NOT VALIDATED as documented.
