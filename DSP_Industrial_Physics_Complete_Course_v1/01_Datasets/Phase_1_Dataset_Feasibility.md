# Phase 1 dataset and reproducibility feasibility review

Version: 0.1, 2026-10-15. Role E with F/K planning contributions. Scope: curriculum mapping and candidate screening only. This is not the final dataset catalogue or code approval.

## Evidence vocabulary

- **Source checked:** original institution/repository documentation inspected using web retrieval.
- **Download/load tested:** actual binary retrieval and parser execution succeeded; this does not verify every metadata claim or educational permission.
- **Pending:** not tested or not established by the inspected primary source.

No notebooks have been written, executed or approved. No dataset is currently cleared for course-wide release. Access observations reflect this session; future classroom availability needs retesting.

## Candidate shortlist

### V1. Case Western Reserve University Bearing Data Center

- Producer: CWRU; authentic instrumented bearing test rig with controlled defects, not a factory fleet.
- Official source: https://engineering.case.edu/bearingdatacenter/download-data-file
- Apparatus: https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures
- Actual tested download: https://engineering.case.edu/sites/default/files/97.mat
- **Download/load tested:** Python urllib returned HTTP 200, 3,903,344 bytes; scipy.io.loadmat loaded X097_DE_time and X097_FE_time, each (243938,1), plus X097RPM (1,1). No login/payment was requested by this request.
- Official baseline table identifies Normal_0 at approximately 1797 rpm and 0 HP. Other pages describe housing accelerometers, MATLAB files, 12/48 kHz collection. **Per-file sample rate, amplitude units/calibration and redistribution licence remain pending:** do not infer these from filename or array length.
- Advantages: small individual files, short classroom subsets, motor operating-condition context.
- Limitations: controlled test rig; fault labels cannot establish a general diagnostic rule. Do not infer propagation time from DE/FE cross-correlation without sensor/acquisition and mechanical-path justification.
- Release decision: conditional on metadata and permission resolution; consider Paderborn instead if unresolved.

### V2. Paderborn University KAt Bearing DataCenter

- Original producer/source: Chair of Design and Drive Technology, https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter
- Official file-selection page: https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download
- Source checked: synchronous current/vibration measurements, auxiliary operating parameters, four settings, twenty 4-second MATLAB recordings per setting; six healthy and twenty-six damaged states, including artificial damage and damage produced in accelerated lifetime experiments.
- Licence: official page states CC BY-NC 4.0 and requires attribution/citation. Noncommercial academic use is supported; check intended distribution context.
- Download: linked measurement-data service; exact selected binary URL, archive size, authentication behaviour, file parser, sensor calibration and channel-specific sample rates **pending**. Do not report a successful download.
- Recommended use: vibration/current alternatives for Weeks 4,6,8,13, using one healthy and one damaged bearing under matched conditions.
- Teaching preparation: instructor extracts and documents a few recordings; preserve original filename and channel metadata. Nested MATLAB structure should be hidden behind a tested readable loader.

### A1. MIMII public 1.0

- Producer: Hitachi, Ltd.; original record https://zenodo.org/records/3384388 ; DOI 10.5281/zenodo.3384388.
- Source checked: industrial-machine recordings from valves, pumps, fans and sliders, with recorded factory background mixed into machine audio. Identify it as measured recordings with constructed noise mixtures, not unmodified field monitoring.
- Source specifies eight microphone channels, 16 kHz, 16-bit samples; public version contains four model IDs. Licence CC BY-SA 4.0.
- Example listed archive: https://zenodo.org/records/3384388/files/6_dB_valve.zip (6.9 GB reported). **Binary not tested**, WAV parsing and archive contents pending. Record is open; unauthenticated binary retrieval not established here.
- Full record is 100.2 GB: unsuitable for compulsory in-class download. Prepare attributed excerpts before class under licence conditions.
- Units: digital sample values/normalised full scale unless calibration is established; never label pressure in Pa or sound-pressure level in dB SPL without calibration.
- Use: Week7 temporal activity; Week13 features on separate files; Week14 preservation of transients. No common clean reference is currently verified, so ground-truth SNR improvement is not available for unchanged recordings.

### E1. UCI Individual Household Electric Power Consumption

- Producer: Georges Hebrail and Alice Berard; https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption ; DOI 10.24432/C58K54.
- Actual download link obtained from original page: https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip
- **Source checked only:** web retrieval refused the binary due to its tool size limit; no parser/download success claimed.
- Source: measured domestic electricity, 2,075,259 rows, minute averages over 47 months; 126.8 MB text / 19.7 MB download. CC BY 4.0; public download link, binary access untested.
- Fields include date/time, active/reactive power (kW), voltage (V), current (A), and sub-meter energy (Wh). Sensor model/calibration pending. Missing values exist despite contradictory variable-table flags; trust narrative and validate files.
- Use a seven-day instructor subset for Week12: timestamps, trends, daily patterns, missingness and aggregation. Domestic measurement is an authentic energy example, not industrial-plant evidence.
- Limitation: minute-averaged values cannot reveal 50/60 Hz waveform harmonics, rapid switching or inverter power quality. No PV channels.

### E2. PVDAQ Public Datasets, OEDI

- Producer/curator: national-laboratory PVDAQ programme with site-owner contributions. Original metadata: https://catalog.data.gov/dataset/photovoltaic-data-acquisition-pvdaq-public-datasets
- Documentation: https://github.com/openEDI/documentation/blob/main/pvdaq.md
- Public file-selection route: https://data.openei.org/s3_viewer?bucket=oedi-data-lake&prefix=pvdaq%2Fcsv%2F
- Source checked: experimental/commercial PV performance records, metadata and environmental channels; typical averaging interval 15 minutes, variable by system. CSV/JSON and Parquet routes exist. Public anonymous S3 access is documented; **no individual signal download/load performed**.
- Licence: Data.gov reports CC BY 4.0; a general OEDI registry advertises CC BY 3.0 US. Confirm applicable record/file terms before redistribution; do not silently pick one.
- Exact site, file URL, file size, columns, sensor units, missingness, clock conventions and recording interval remain pending.
- Best Week12 primary candidate, with UCI as fallback; direct contribution to Solar Technology Systems/Renewable Energy. Site-specific output changes require irradiance, temperature and maintenance context; an outlier alone does not establish a panel fault.

## Recommended shared investigation progression

Use at most three real-data families in the compulsory course: one selected vibration set, one acoustic set, one slow energy set. V1/V2 are alternatives, not both compulsory. E1 is E2 fallback, not a second mandatory Week12 investigation.

| Weeks | Proposed data and different educational purpose | Important boundary |
|---|---|---|
| 1 | A short excerpt from the chosen vibration or acoustic family; measurement metadata and a decision question | No algorithm survey masquerading as mastery |
| 2 | Controlled sampled sinusoid plus comparison with documented real acquisition rate | Real files alone cannot prove what aliased before acquisition |
| 3 | Controlled quantiser applied to a measured excerpt and labelled simulation | Re-quantisation does not recover original ADC resolution/calibration |
| 4 | Vibration excerpt; RMS, bias, spread and noise descriptions | Snapshot characterisation, not trend modelling |
| 5 | Controlled impulse response and input; physical linear sensor model | A modelled response is not a measured system identification result |
| 6 | Vibration excerpt; spectral amplitude/PSD and finite-record limitations | One stationary window; no STFT lesson |
| 7 | Acoustic valve/slider excerpt; when events occur in a spectrogram | Fixed-window tradeoff; no full wavelet preview |
| 8 | Different transient excerpt from the same family; CWT scale-frequency/event localisation | Matched event question, not repeating the Week7 plotting exercise |
| 9 | Measured excerpt plus controlled additive interference; FIR attenuation and delay | Preserved original is a reference only for intentionally added noise |
| 10 | Comparable task; IIR SOS, stability and causal/offline distinction | Compare constraints rather than repeat FIR design terminology |
| 11 | Known delayed controlled pair, optionally based on measured audio | A constructed delay is labelled; do not claim actual industrial propagation measurement |
| 12 | PVDAQ site or UCI seven-day subset; timestamps, aggregation, trend and autocorrelation | Slow aggregates cannot support power-waveform harmonic claims |
| 13 | Distinct normal/anomalous acoustic/vibration files; feature threshold and false positives | Separate reference/testing recordings; no supervised ML pipeline required |
| 14 | Previously understood family, different excerpt; compare enhancement against preservation criteria | Evaluate noise/transient tradeoff; no second FIR/IIR design lecture |

This progression is an instructional recommendation, not evidence that all selected excerpts already exhibit suitable phenomena.

## Phase 4 F/K code verification gate

Use Python, NumPy, SciPy, pandas, Matplotlib, PyWavelets and Jupyter. Fix and record tested versions after execution, rather than inventing a lockfile now. Verify in a clean environment from instructor-prepared local subsets so classroom time is spent on DSP, not large downloads. Independently test the online preparation path separately.

For each source/subset record: retrieval date, original URL and file, SHA256, licence text/link, selected channel and sample indices/timestamps, transformation history, units, rate and clock assumptions. An excerpt retains its original dataset identity. Never interpolate or filter silently. Store original and teaching arrays separately.

Required numerical reference checks: sinusoid FFT amplitude and PSD conventions; alias frequency; STFT chirp placement; CWT pseudo-frequency with known sinusoid; causal filter phase versus zero-phase edge effects; IIR SOS response/stability; correlation lag direction with known delay; rolling-window boundary behaviour and missing values; anomaly false positives against held-out normal data; denoising damage to known impulses. Controlled references justify software verification even when classroom data are real.

Suggested teaching-resource targets, to verify later: preloaded notebook under one minute per main run, subsets normally below 20 MB, plotting decimation explicitly separated from analytical resampling, no installation during the 120-minute class. These are targets, not measured performance.

## Unresolved decisions before production

1. Choose V1 after licence/rate/units resolution, or V2 after actual subset loading; no candidate is automatically preapproved.
2. Obtain manageable legal MIMII subset; if preparation is infeasible, find a smaller original acoustic release rather than requiring a 6.9 GB student download.
3. Select and inspect a PVDAQ site with adequate metadata; use UCI only if that fails and identify its domestic scope.
4. Verify a real transient suitable for CWT before committing that activity. If absent, use a justified controlled impact plus an authentic comparison and mark the limitation.
5. Do not promise authentic measured time-delay estimation unless synchronised sensor geometry/clock metadata become available.
6. Record download failures distinctly from absent datasets or licence restrictions. A browser retrieval size limit is not proof that the download is broken.
