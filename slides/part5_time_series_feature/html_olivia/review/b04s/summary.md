# Part 5 HTML batch b04s

Seven scenes, 21 animation steps, slides 10–16 of the 42-page Olivia deck. The headlines, body text, and Remember lines match the batch, storyboard draft, and workbook. The seven workbook rows are marked Draft and have blank slide IDs, so I matched them by headline.

| Slide | Address | Composition | What moves | Review |
|---|---|---|---|---|
| 10 · Centres on record | f7799d | Two recorders on one −2 to 20 scale | The seventh stem rises to 20. The mean moves to 2.25 and the median stays at 0. | The common scale makes the spike prominent and compresses ordinary stems. |
| 11 · Window variance | 00f523 | Signed departures become squares and then one area block | Eight tiles pack to area 20. The block divides into eight equal parts and one part of 2.5 remains. | The division is clearest after the pieces settle. |
| 12 · Window SD | e092b1 | Area square and shared horizontal ruler | The square’s side drops and slides onto the ruler. The turned D trace runs past the two guides at ±1.58. | The ruler labels are small in the 390 px view. |
| 13 · Spread with offset | 83cec0 | Two frames in one shaft | The copy lifts by 4. The mean and distance arrows rise together and both SD readouts settle at 1.58. | Both distances stay visible through the lift. |
| 14 · Peak span | 551d76 | Stream feeding a caliper and a separate ruler | The jaws separate to span 4. The zero-based ruler extends to 2. | The thin ruler is easier to read on the lecture display. |
| 15 · Extremes with offset | a34e8b | Two records on one wall and a fixed zero floor | The second frame lifts. Its span stays at 4 as its absolute-peak arrow grows from 2 to 6. | The thick zero line anchors the two measurements. |
| 16 · Root mean square | 6a69e8 | Three stations for the signal, squared samples, and mean/root | The two impacts contribute area 16 each. The tray levels across eight samples and 2.00 returns to B. | The return mark is clearest after the calculation settles. |

## Files

- Seven scene bodies in part5_time_series_feature/js/bodies/, seven generated pages in part5_time_series_feature/slides/, plus the rebuilt index.html and slide-manifest.json.
- One marked b04s block in each of part5_time_series_feature/css/theme.css and part5_time_series_feature/js/motion-kit.js.
- compositions.md, test_kit.js, shoot.py, and the [contact sheet](contact.jpg), paired captures, and browser reports in this folder.

## Verification

- Ran make_slides.py with zero wording differences, node --check on the seven scene scripts and motion kit, and node test_kit.js with 11 passing tests.
- Captured 21 desktop step pairs at 1920×1080 and seven reading-view pairs at each of 500×900 and 390×844. All 35 showed motion, with zero layout, label, or browser errors.
- The house auditor passed each slide’s layout at 13 sizes. Its deck-wide checks report the standalone Closing section, nine over-height roadmap or outline panels, and the generic 36-word advisory. The DSP storyboard allows up to 60 words.
- The final 1920×1080 draw-time p95 values for slides 10–16 were 8.92, 10.32, 10.78, 10.16, 11.08, 9.98, and 11.86 ms. Earlier runs hit intermittent slower frames. The focused reruns preserved the same browser and measurement procedure.
