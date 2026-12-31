# Part 5 HTML repair round 2

| Slide | Address | Change | Lowest step-average FPS |
| --- | --- | --- | ---: |
| Fixed window | 18f58d | Three four-sample trays travel in chronological order. Each closed tray has a separate 1 s row. | 60.04 |
| Window mean | b3db99 | Fixed upright triangle and base beneath the tilting beam, with the Remember plate below the drawing. | 60.05 |
| Window median | 156b9e | Four visibly different heights, grounded walking on one floor line, and foreground occlusion when people pass. | 59.67 |
| Window variance | 00f523 | Eight proportional squares below their own stems, totaling 20, and space for the variance units. | 59.67 |
| Spread with offset | 83cec0 | Side-by-side stem plots on a shared acceleration scale, both with SD 1.58 m/s². | 60.05 |
| Extremes with offset | a34e8b | Both sentences have full-width lines above the chart. The chart displays the 4 m/s² span and the 6 m/s² shifted absolute peak. | 59.66 |
| Root mean square | 6a69e8 | Two labeled squares and six zero marks stay visible as eight equal shares fill, then a share's side travels to the 2.00 readout. | 60.05 |

Edited the seven corresponding scripts in `part5_time_series_feature/js/bodies/` and slide-local rules in `part5_time_series_feature/css/theme.css`.

Ran `node --check` on all seven scripts and `node test_kit.js` (9 of 9 passed). Ran `make_slides.py` against a temporary copy of the deck to preserve other workers' generated pages. It reported 64 pages, 102 scene slides still to build, and no WORDS DIFFER entries.

Reviewed four render captures per step, 84 in total at 1920×1080. Chrome desktop and 500×900 reading checks reported zero layout, label, or runtime errors. Desktop p95 draw times peaked at 5.51 ms. Frame sampling checks the displayed moments, while the projection audit checks the house font and margin rules at 13 viewports.

All seven slides passed the viewport projection checks. The deck-wide audit exited with status 1 for the Closing outline and also listed overflow on nine other slides. See the projection report for the deck-wide findings.
