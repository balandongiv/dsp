# Part 5 HTML, batch b02

Eight scenes were built from the storyboard and seven b01 scenes were repaired. Open the [deck](../../part5_time_series_feature/index.html) or start with the [batch contact sheet](contact.jpg) and [b01 repair sheet](repairs.jpg).

| Scene | Address | Composition | What moves | Review |
|---|---|---|---|---|
| Cover | #/s/4be103 | House title above a motor and recorder | The bearing turns, samples run, and the bracket drops a tag | The trace stays visible through the handover to the tag. |
| Why features | #/s/de0b25 | Power and factory landscape on a paper recorder | Two drives turn, a trailing bracket routes samples to a plate, and a cursor replays part of the strip | The blank rolling bar gives the plate a role without presenting a measured value. |
| Turbine warning | #/s/c465f3 | Powerhouse cutaway beside two columns | Water flows and the generator and runner turn together | The columns share zero. The 840 µm column is 5.25 times the height of the 160 µm column. Motion is deliberately quiet beside the fixed comparison. |
| Equal noise | #/s/981dd7 | Production rooms on a shared floor | Workers walk, both machines hum, and an occasional strike sends out stronger arcs | The equal meter bars remain visible. The impact is easiest to see in the second pair. |
| Cell lead | #/s/d91873 | Electric-car cutaway over a time road | A cursor crosses the span from the feature mark to the clear voltage drop | The orange cell identifies cell 25. The fixed dimension shows 240 s. |
| AI question | #/s/9e4c93 | Signal fork with forecast window and ranking podium | The signal scrolls through the forecast, and schematic engines change places | AUROC marks 0.731 and 0.957 share a scale from 0.5 to 1. Small labels are easiest to read on the stage. |
| New bearing limit | #/s/3483ec | Sorting rail and two bins | Record slices first reach both bins. A gate then routes complete bearings | Face marks distinguish the newly held-out bearing from those seen earlier. |
| Decision handover | #/s/2a7df5 | Two people across a workbench | Three pieces arrive on a tray, and a cursor replays the saved waveform while the live record runs | The card shows a saved section of the live schematic trace. |
| Why one spike | #/s/c7286b | Same person lying and standing with chest leads | The trace runs between the leads, and an artifact is marked | The mattress, pillow and electrode are visible. No trace crosses either face. |
| Why length | #/s/dab700 | Four-chamber cutaway beside three strips | The atria contract first, then the ventricles. The trace and cursor continue | The four chambers, septum and major tubes read as a schematic. |
| Length definition | #/s/ce3dff | Recorder and inset below the revision line | The inner bracket contracts around the same sample | Both fractions have clear space and the connecting lines enter after the bracket contracts. |
| Seesaw tail | #/s/0ac45d | Long beam and three near bags | The far bag shifts and the beam tips | The near-bag caption is to the left of the bags and clear of the sentence. |
| Why skew | #/s/1e11ef | Two machined surfaces | The probe follows each surface | The schematic label sits above the peaks. |
| Skewness signal | #/s/f381e2 | Traces beside counts and readouts | A control clips one of B’s swings, changing its skewness | The acceleration unit has its own space inside the first row. |
| Length with glitch | #/s/49d031 | Two sample windows with a common center | The lower view zooms and its cursor and kurtosis update | The shared glitch label sits above the plotted signal. |

## Verification

- The storyboard build produced 35 pages with no wording differences. The eight new slides occupy 22 motion stages.
- All 15 owned scenes parsed with `node --check`. All nine targeted `node html/test_kit.js` tests passed.
- `shoot.py` captured 42 desktop pairs at 1920 × 1080 and 15 final-state pairs at each of 500 × 900 and 390 × 844. All pairs showed motion. The final desktop p95 ranged from 8.28 to 12.32 ms. Label, layout and browser-script checks reported zero issues on the final captures.
- `audit_projection.py` passed the layout of all 35 slides at all 13 sizes, and navigation passed. It separately reported an outline expectation for the standalone Closing section, nine existing roadmap or outline overflow advisories, and the generic 36-word advisory for slides that use the approved DSP allowance.
- Files changed include the 15 scene bodies, shared drawing primitives in `js/motion-kit.js`, slide-specific `css/theme.css`, the cover and seven generated slide pages, `index.html`, `slide-manifest.json`, `html/compositions.md`, and `html/shoot.py`. The browser reports and review images are in this directory.
