# Independent Python verification — final frozen-source audit
F independently executed all 28notebooks during development. After editorial freeze, the lead coordinator refreshed all 28exact-source runs; F independently audited every final SHA256 against actual source, PASS status, all 162code-cell results and empty teaching-cell stderr. The distinction preserves execution ownership. Final source matches every recorded notebook hash.

|Week|Edition|Code cells|Seconds including figures|Peak process RSS MiB|Status|
|---|---|---:|---:|---:|---|
|01|Lecturer|5|0.48|160.3|PASS|
|01|Student|5|0.491|160.19|PASS|
|02|Lecturer|6|1.157|170.82|PASS|
|02|Student|6|1.255|170.85|PASS|
|03|Lecturer|6|0.53|123.91|PASS|
|03|Student|6|0.518|123.83|PASS|
|04|Lecturer|5|2.112|238.11|PASS|
|04|Student|5|2.099|238.08|PASS|
|05|Lecturer|6|0.493|120.52|PASS|
|05|Student|6|0.477|120.53|PASS|
|06|Lecturer|5|1.32|175.72|PASS|
|06|Student|5|1.344|175.84|PASS|
|07|Lecturer|6|1.225|192.09|PASS|
|07|Student|6|1.277|191.78|PASS|
|08|Lecturer|6|0.932|170.93|PASS|
|08|Student|6|0.838|170.32|PASS|
|09|Lecturer|5|1.237|192.35|PASS|
|09|Student|5|1.241|192.19|PASS|
|10|Lecturer|6|1.295|188.41|PASS|
|10|Student|6|1.403|188.36|PASS|
|11|Lecturer|7|0.905|165.3|PASS|
|11|Student|7|0.94|165.36|PASS|
|12|Lecturer|5|0.452|120.44|PASS|
|12|Student|5|0.5|120.52|PASS|
|13|Lecturer|7|0.518|136.94|PASS|
|13|Student|7|0.553|136.87|PASS|
|14|Lecturer|6|1.281|172.82|PASS|
|14|Student|6|1.272|172.71|PASS|

Evidence: `Final_Source_Hash_Manifest.json`, per-cell stdout/figures/executed notebooks in `fresh_process/`. Runtime excludes Python startup but includes figure rendering; RSS is peak whole-process memory. All 28 code runs PASS; no teaching cell warnings/errors. Earlier missing cell ID warnings were fixed before final freeze.

## Numerical and data checks
12 controlled independent reference cases PASS and6 extra tests extracted from actual notebook helper functions PASS. Detailed commands/source/logs: `test_reference_cases.py`, `test_actual_helpers.py`, `actual_helper_test_log.txt`. Additional W12 alternative 30 min calculation gives10020 valid summaries versus9960 at 60 min. Prepared validator reloads13 files and checks SHA256, finite arrays, dimensions, rates and minute grid; it does not establish physical calibration. Dataset retrieval/provenance/regression evidence is maintained in 01_Datasets.

## Environment and limitations
Python/library versions in `Environment.md` and `F_Environment.json`; notebook frontend 7.6.3 installed and CLI version checked by lead. No DSP dependency changed during editorial freeze. All notebooks execute in fresh Python/IPython cell processes with Agg figures. TCP/IPC Jupyter startup is blocked by environment socket permissions; live Jupyter kernel/interactive transport is NOT VALIDATED. Fully isolated clean installation and classroom pilot remain deployment checks. This is genuine cell code execution, not a fresh Jupyter kernel certification.

Representative actual figures visually inspected for every week; two substantive F review passes and closed minor findings are documented in Final_Quality_Audit/F_Pass_1.md and F_Pass_2.md. No unresolved major/critical F issue remains.
