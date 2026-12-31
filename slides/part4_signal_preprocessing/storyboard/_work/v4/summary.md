# Part 4 storyboard v4 summary

The draft has **91 slides, 180 minutes and 36 glossary entries**, covering all 32 terms in the supplied list. The storyboard checker reported **0 errors and 0 warnings**. The repository’s Excel builder and reader preserved every slide field across a temporary workbook round-trip.

| Section | Slides | Minutes |
|---|---:|---:|
| Opening | 8 | 13 |
| Describe a record in numbers | 9 | 24 |
| Judge signal quality | 17 | 34 |
| Fill missing data | 14 | 28 |
| Detect outliers | 14 | 30 |
| Correct the baseline | 10 | 20 |
| Scale and split | 11 | 20 |
| Applications, recap and close | 8 | 11 |
| **Total** | **91** | **180** |

Applications take 8.5 minutes. Recap and close take 2.5. The draft proposes moving descriptive statistics ahead of signal quality and updating the grouped lesson-plan timings.

## Numerical checks

All numbers specified in the brief agree at the stated precision. The base record gives mean 5, median 4.5 and population SD 2 mm/s. Replacing 9 with 25 gives mean 7, the same median, SD 6.93 mm/s and a z-score of 2.60. The IQR upper fence stays at 7.75 mm/s and the Hampel distance limit stays at 2.22 mm/s. With the original reference, the min-max value of 5 is 0.43.

Signal A gives signal power 0.500 (m/s²)², noise power 0.00150 (m/s²)² and SNR 25.2 dB. The slider holds the clean sine and its power fixed as it increases the seeded noise. At noise gain about 18.26, the powers are equal and the SNR is about 0 dB. The motor gap estimates 0.905 m/s² against 0.935 m/s² held back. The room gap estimates 25.40 °C against 26.95 °C held back.

## Five slides to review first

| Slide | Limitation |
|---|---|
| `preprocessing-organisation` | Several operations and three later-part references compete for attention on one preview slide. |
| `ai-objection` | The two schematic strips communicate the study’s distinction qualitatively. Students cannot see the size of the difference. |
| `quartiles` | The move from fixed groups to fractional ranks is the sharpest jump in abstraction in the hand calculations. |
| `curvature` | Three reference checks illustrate a curved correction and leave the model’s performance between checks unverified. |
| `wearable-mask-case` | The acceleration proxy illustrates input error. It does not quantify a change in classifier performance. |

## Files and verification

- `../../draft.json` is the joined draft in the storyboard directory. The nine `topic_<n>.json` files are the staged source rows. `calculate_examples.py` reproduces the numerical examples against the existing A and B simulation definitions.
- Ran `board.py status`, `inbox`, `ack`, `post`, `lock` and `unlock` under the worker’s own name.
- Ran `storyboard.py plan part4`, `storyboard.py check part4` and the example calculator with the specified Anaconda Python. Verified the temporary workbook through the repository’s build and read functions.
