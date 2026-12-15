# Dataset catalogue — production preparation v0.2

Phase1 mapping was approved by the user. This catalogue supersedes screening status only; the original screening document is retained as Phase_1_Dataset_Feasibility.md. Prepared subsets remain identified as subsets of their original releases. Data verification does not imply notebook execution approval.

## Available local measurements

| Family | Prepared files | Verified access/parser | Original sampling/units | Classroom scope |
|---|---|---|---|---|
| Paderborn KAt bearing test rig | prepared/paderborn_healthy.npz; _healthy_2.npz; _healthy_3.npz; _damaged.npz; _damaged_2.npz; _damaged_3.npz; matching JSON metadata | Official K001.rar and KA01.rar retrieved without account/payment; libarchive and scipy.io.loadmat executed | Nominal64kHz documented by original paper and checked against original time span. MATLAB amplitude Unit fields empty: preserve native amplitude, no g/m/s²/A claim | Measured waveform, relative statistics/spectra/filtering/features; separate original recordings for reference and evaluation |
| MIMII public1.0 valve | prepared/mimii_valve_normal.npz; _normal_2.npz; _normal_3.npz; _abnormal.npz; _abnormal_2.npz; _abnormal_3.npz; matching JSON | Official Zenodo archive HTTP206 range access; ZIP member CRC and scipy.io.wavfile parsing executed |16000Hz,8-channel16-bit integer audio verified from WAV. x=channel0/32768, normalised digital full scale | Measured machine sound with measured factory background mixed in; spectrogram/localisation/relative features |
| UCI household electricity | prepared/household_week.csv; matching JSON | Official ZIP retrieved unauthenticated, zipfile and pandas parsed successfully |60s recording interval; value/power_kw=minute-averaged active power kW; voltage_v V; current_a A | Seven-day time-index/rolling/trend investigation; domestic energy measurement, not PV or industrial-plant measurement |

Each JSON records attribution, source URL, licence, original member/archive hashes where available, transformations and limitations. Data_Validation/validation_manifest.json records actual sample counts, prepared hashes, missingness and finite-array checks. Read this rather than assuming all recordings have identical lengths.

## Shared loader contract

For fast NPZ files: x is one-dimensional signal, fs is nominal samples/s, t is seconds, unit is a string. Extra channels may be present. Paderborn t is the unmodified producer-exported time vector; MIMII t is generated sample-relative n/fs. Do not call MIMII t an original clock timestamp. For consistent nominal-grid DSP, notebooks may explicitly construct np.arange(len(x))/fs while preserving source t for audit.

Paderborn exported timestamps show small sample-step variation; not every record has exactly256001 values. Primary healthy and healthy_2 nominal/time-span agreement is excellent; some other recordings differ by about0.04%. These records support introductory amplitude-shape/frequency exercises, not precision clock/timing metrology. Plot time with stated convention. No resampling or amplitude calibration has been silently applied.

Slow CSV columns: timestamp,value,power_kw,voltage_v,current_a. value duplicates power_kw for the shared loader. All10080 original rows selected; two missing measurement rows retained as NaN. Timestamps remain naive because the original source does not establish timezone. Missingness activities may use these real gaps; deliberately injected gaps must be labelled separately.

## Authenticity and diagnosis boundaries

Paderborn is an instrumented research test rig, not a factory deployment. K001 is healthy; KA01 is artificially damaged; matched operating condition does not prove transferability to field machinery. The dataset supports comparisons, not a universal fault-diagnosis rule. Relative differences depend on sensor chain and operating state.

MIMII combines measured machine signals and background recordings into documented noise conditions. It is neither wholly synthetic nor untouched field monitoring. Digital full-scale amplitude is not calibrated acoustic pressure or dB SPL. The source does not supply a verified clean reference for these selected noisy clips; no unchanged-recording SNR improvement claim is allowed.

Household minute averages cannot resolve power-line waveform harmonics or fast inverter switching. Solar connections should be described as transfer of slow-monitoring methods; the dataset contains no solar-production channel.

## Sources and selection decisions

Paderborn original release/licence: https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter ; file service https://groups.uni-paderborn.de/kat/BearingDataCenter/ ; measurement paper https://mb.uni-paderborn.de/fileadmin-mb/kat/PDF/Veroeffentlichungen/20160703_PHME16_CM_bearing.pdf .

MIMII original record: https://zenodo.org/records/3384388 . Exact archive/member and attributable transformations are recorded in each JSON. Extracting a few members with HTTP byte ranges avoids a compulsory6.9GB download; full archive integrity was NOT checked, but individual decompression CRC checks were.

UCI original: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption . First10080 rows form the prepared subset; this is not a new original dataset.

CWRU download/parser test remains historical evidence in Data_Validation; no CWRU data are redistributed because licence and calibration remain unresolved. PVDAQ remains a useful future source, not a verified classroom dataset in this release. No Kaggle authentication is required for the prepared course.
