# Dataset validation results — v0.2

Executed 2026-10-14T22:50:16.687961+00:00. All 13 prepared data files reloaded and passed contract assertions. This is dataset validation, not weekly notebook validation.

Environment: Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3. Full subset reload/check runtime 0.212 seconds on this host; student-computer runtime is not measured.

| File | Bytes | Samples/rows | Nominal rate | Status |
|---|---:|---:|---|---|
| mimii_valve_abnormal.npz | 2435493 | 160000 | 16000.0 | PASS |
| mimii_valve_abnormal_2.npz | 2292119 | 160000 | 16000.0 | PASS |
| mimii_valve_abnormal_3.npz | 2343440 | 160000 | 16000.0 | PASS |
| mimii_valve_normal.npz | 2306043 | 160000 | 16000.0 | PASS |
| mimii_valve_normal_2.npz | 2412945 | 160000 | 16000.0 | PASS |
| mimii_valve_normal_3.npz | 2417738 | 160000 | 16000.0 | PASS |
| paderborn_damaged.npz | 3767746 | 256000 | 64000.0 | PASS |
| paderborn_damaged_2.npz | 3759207 | 256095 | 64000.0 | PASS |
| paderborn_damaged_3.npz | 3772149 | 256003 | 64000.0 | PASS |
| paderborn_healthy.npz | 3730254 | 256001 | 64000.0 | PASS |
| paderborn_healthy_2.npz | 3728788 | 256001 | 64000.0 | PASS |
| paderborn_healthy_3.npz | 3718231 | 256087 | 64000.0 | PASS |
| household_week.csv | 430994 | 10080 | 60-second interval | PASS |

Assertions: hashes match per-file metadata; NPZ dimensionality, finite x/t, increasing t, declared sample count; nominal Paderborn rate agrees with overall time span within0.1%; WAV16000Hz with8 channels; CSV10080 rows at60s with value=power_kw and missingness retained. Six independent Paderborn records and six independent MIMII clips are available; these are not six independent machines.

Paderborn exported timestamp steps vary and amplitude calibration remains unresolved; native amplitudes only. MIMII audio has no pressure calibration. UCI timestamps have no verified timezone. These explicit limitations remain despite successful assertions.
