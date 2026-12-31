# Wavelet Transform, Multiresolution Analysis & Industry Applications

Topic 1: Non-stationary signals and the STFT. Take-home: A fixed window cannot show a short event and a slow trend equally well. Window length and overlap set the STFT trade-off.
Topic 2: Reading a spectrogram. Take-home: A spectrogram shows when each frequency is present and how strong it is. Read onset, duration and band power before trusting a feature.
Topic 3: Wavelets and multiresolution. Take-home: A wavelet is scaled and translated; small scales locate fast change, large scales show slow trends. Multiresolution analysis reads one signal at several time scales.
Topic 4: The DWT and wavelet processing. Take-home: The DWT splits a signal into approximation and detail coefficients, level by level. Thresholding, feature extraction and compression all act on these coefficients.
Topic 5: Comparing FFT, STFT and wavelets. Take-home: Choose the method by the question: global, local, or multi-scale. Compare results on the same data and report the cost of the wavelet analysis.
Topic 6: Applications in industry and AI. Take-home: Wavelet features help find impacts, arcs and cracks in noisy records. Every reported result has a test setting; check it before deploying.

## 1. `cover` topic 0, cover, 1 min (ends at 1)
**Wavelet Transform, Multiresolution Analysis & Industry Applications**
Text: Part 11
Screen: Use the house cover with the lecture title and part number. Behind them place one pale pulse nested in a broad blue wave.
Data: illustration
Why here: Name the topic before showing what each method can see.
Talk: Introduce Part 11 by pointing to the pulse and the slower wave. | Each feature has a different duration. | The road map starts with the question that makes this distinction matter.

## 2. `roadmap` topic 0, roadmap, 1 min (ends at 2)
**Road map**
Text: Non-stationary signals and the STFT / Reading a spectrogram / Wavelets and multiresolution / The DWT and wavelet processing / Comparing FFT, STFT and wavelets / Applications in industry and AI
Screen: House blue panel with six numbered cards. Draw a moving frame, a frequency ridge, two widths, a branching split, a comparison and a bearing.
Data: illustration
Why here: Preview the route from a changing signal to a choice of method and an application.
Talk: Start with fixed windows and learn to read the display. | Then compare wavelet scales and processing choices. | Finish with engineering applications and the conditions attached to their results.

## 3. `why-wavelet-transforms` topic 0, why, 1 min (ends at 3)
**Why should I learn wavelet transforms?**
Text: Find when a brief change happens while keeping sight of slower changes.
Labels: Schematic
Screen: A trace runs across 0–4 s at 1 s per screen second. A blue 4 s cycle contains an orange 0.2 s pulse near 2 s.
Steps: Start with a pale empty axis and one blue recording point at zero. > Let the point trace towards 4 s. At 2 s it draws the orange pulse and then completes the blue cycle. [Text 1]
Data: synthetic: sine period 4 s plus a 0.2 s pulse centred at 2 s
Why here: Give the lecture one purpose that the cases can test.
Talk: Point to the short change and the longer motion in one record. | Different measuring widths answer different questions about it. | Start with an arc classifier that uses wavelet-based features.

## 4. `pv-arc-test` topic 0, why, 1.5 min (ends at 4.5)
**A solar arc classifier still missed two arcs.**
Text: A 2026 solar test-bench classifier using wavelets reached 99.89% test accuracy. / Two 200 V, 7 A arc samples were labelled normal. / Report finding. Missed arcs call for checking local fault features (11.9.8).
Labels: Schematic
Screen: Dark blue solar test bench silhouette at left, two classification lanes at right. Use two orange tokens for the two reported errors only.
Steps: At arrival stop two orange sample tokens at the inlet of the analysis lane. Leave both destination lanes empty. > Move the tokens through the classifier inlet in one second. Hold beside the aggregate accuracy, without drawing an implied sample tally. [Text 1] > Move both tokens together into the normal lane and leave their original arc identity marked on them. [Text 2] > Extend a leader from the normal lane back to the two arc tokens so the source of the review remains visible. [Text 3]
Data: E1 (schematic of reported result)
Why here: A practical use can have high aggregate accuracy while leaving errors that matter.
Talk: The paper reports a hybrid classifier on test-bench data. | The slide shows the two errors, with no claim about prevention or the contribution of wavelets alone. | Ask what the method can lose when the wavelet is poorly chosen.

## 5. `newborn-noise-objection` topic 0, why, 1.5 min (ends at 6)
**A wavelet choice can leave a poorer ECG.**
Text: A 2024 study added white noise to 19 newborn ECG records. / At 30 dB input signal-to-noise ratio, db1, db2 and db3 each made at least one result worse by that measure. / Report finding. Check wavelet choice with a reference (11.4.7).
Labels: Schematic
Screen: Use a horizontal before-to-after track for each named setting. Show direction only, with identical arrow lengths and no quantitative axis.
Steps: At arrival dock three dark markers on their input tick marks with the records grouped above them. > Carry a bundle representing the 19 recordings into the input region and stop beside the white-noise condition. [Text 1] > Lower one direction marker for each setting over one second. Use arrowheads and no output values or record identifiers. [Text 2] > Slide a vertical guide through the three input ticks and leave it there as the comparison reference. [Text 3]
Data: E2 (schematic of reported result)
Why here: The strongest objection is that the method can worsen a measured result. A reference is needed to tell.
Talk: Here the signal-to-noise ratio is a comparison of signal and added noise, based on assumed-clean records. | The affected record may differ across settings. This was a noise-addition experiment. | Ask whether a useful frequency band can likewise be missed.

## 6. `bearing-band-miss` topic 0, why, 1.5 min (ends at 7.5)
**An inner-race fault band stayed hidden.**
Text: A 2024 comparison used Paderborn bearing data with combined faults. / The empirical wavelet transform did not visibly separate the inner-race fault band. / Report finding. Compare the extracted bands against expected fault bands (11.6.6).
Labels: Schematic
Screen: Use Figure 19(a) from the paper. Above it place the expected inner-race band bracket. If no figure is available, use a plain band guide with no spectrum.
Steps: Hold the vertical cursor left of Figure 19(a) and the expected inner-race bracket just above the spectrum. > Sweep the cursor across the frequency rail where Figure 19(a) presents the Paderborn comparison output. [Text 1] > Stop inside the expected inner-race band. Project its bracket down to the figure to show the location to inspect. [Text 2] > Run the cursor out to the right and leave the expected location marked against the original result. [Text 3]
Data: E4 (schematic of reported result)
Why here: A data-adapted method can miss a target feature in the particular comparison.
Talk: Inner race means the bearing ring nearest the shaft. | The paper compares methods on combined-fault data. | Ask when a known target shape gives us a direct way to search.

## 7. `black-hole-template-search` topic 0, why, 1.5 min (ends at 9)
**A known waveform gives another way to search.**
Text: LIGO’s 2016 GW150914 report describes two separate searches that matched the data to predicted waveforms. / Report finding. A known pattern gives a direct search option (see 11.8).
Labels: Schematic
Screen: One dark input ribbon at left and two parallel routes at right with outline template symbols. Avoid numerical scores or an event trace.
Steps: At arrival the two receiving routes are empty. A single labelled data ribbon is held at the fork. > Advance two identical copies of the ribbon down the separate search routes over one second. Stop beside the template symbols. [Text 1] > Glide each outline template a short distance along its ribbon to illustrate matching. Stop before any detection output. [Text 2]
Data: E10 (schematic of reported result)
Why here: Close the opening by making method choice depend on prior knowledge of the target.
Talk: This is the black-hole observation described in the 2016 summary. | The lanes represent two analyses of the same data. | The comparison with wavelets is the lecture link. Begin with the question every method faces: which properties change with time?

## 8. `non-stationary-signals-and-stft` topic 1, outline, 1 min (ends at 10)
**Non-stationary signals and the STFT**
Text: A fixed window cannot show a short event and a slow trend equally well. / The STFT gives local frequency content; window length and overlap set the trade-off.
Screen: House blue panel with all six road-map cards. Keep the first card at full opacity. Set future cards to 40%.
Data: illustration
Why here: Connect the failure of a whole-record summary to the fixed-window method that follows.
Talk: Begin with signals whose behaviour changes over time. | A fixed frame gives each measurement a place on the time line. | Carry the fixed-width limitation into the later wavelet topics.

## 9. `why-stationarity` topic 1, why, 1.5 min (ends at 11.5)
**Why learn stationarity? Seizures had statistically steady intervals.**
Text: A 1999 study used 21-electrode recordings from ten patients receiving electroconvulsive therapy. / Most induced seizures had intervals of at least a few seconds that met several tests for steadiness. / Check which part of the record can be treated as statistically steady.
Labels: Schematic
Screen: Show a patient-free electrode map with 21 dark dots and a blank grey analysis rail. No voltage trace or invented time coordinates.
Steps: Hold an empty cursor at the left edge and show the dots on the electrode map. > Move a reader past the electrode dots and collect them as one multichannel record strip on the rail. [Text 1] > Advance a small blue viewing frame along the rail and stop on one bracket labelled at least a few seconds in the text. No individual interval boundaries are asserted. [Text 2] > Draw the frame edges down to the rail to bind the steadiness judgment to one interval. [Text 3]
Data: E11 (schematic of reported result)
Why here: The steadiness judgment can be local even within a seizure.
Talk: The patients received treatment and the seizures were induced. | The reported criteria establish the finding for intervals. | Now watch how stable behaviour can coexist with motion.

## 10. `stationarity-analogy` topic 1, analogy, 1.5 min (ends at 13)
**A tap can keep the same flow while water moves.**
Text: Equal cups collect similar amounts while the setting holds. / Turning the handle changes the amounts.
Labels: Schematic / Same fill time
Remember: Compare equal spans to see whether the usual behaviour changes.
Screen: Dark tap above four clear cups on a grey conveyor. Each cup dwells for 1 s. Blue water rises to similar marks in the first two cups and higher in the last two.
Steps: At arrival cup one rests directly below the spout with its blue level at zero. > Run two 1 s pours. Between pours move the next cup into place while a gutter diverts the flow. [Text 1] > Rotate the handle farther open before cup three is filled. Keep the larger stream for cups three and four. [Text 2] [Remember]
Data: illustration
Why here: Cups represent equal spans, their levels a summary and the handle a change in operating conditions.
Talk: The water moves throughout. | One cup alone cannot show whether the usual flow changed. | The tap sets a flow rate. A signal can change spread or correlation as well as average.

## 11. `stationarity-definition` topic 1, definition, 2 min (ends at 15)
**A non-stationary signal changes its usual behaviour.**
Text: One clue is a changing mean level. / Mean = sum ÷ count. / Here the means are 2 ÷ 2 = 1 and 6 ÷ 2 = 3.
Labels: Schematic / Sample value
Remember: A stable mean alone cannot establish stationarity. Spread and dependence can also change.
Screen: Four blue samples 0, 2, 2, 4 on a horizontal sample axis from 0 to 3. Two equal orange brackets cover samples 0–1 and 2–3.
Steps: Hold a blue recording point at sample 0 with both bracket interiors empty. > Draw the samples from left to right. Lift the two brackets just above their respective pairs to compare them. [Text 1] > Slide the two blue values per bracket into two addition boxes and count the two entries into each denominator. [Text 2] > Carry 1 and 3 back from those boxes to horizontal marks through the corresponding pairs. [Text 3] [Remember]
Data: synthetic: four sample values [0, 2, 2, 4]
Why here: Connect stationarity to a measurement students can calculate from the picture.
Talk: In wide-sense stationarity the expected level is constant and covariance depends only on lag. | These are sample estimates. A random fluctuation between them is insufficient as proof. | Look next at regular oscillation with a change in operating level.

## 12. `stationarity-signal` topic 1, signal, 1.5 min (ends at 16.5)
**A level shift changes the mean while oscillations continue.**
Text: The mean moves from 0 to 2 units at 2 s. / Both spans have the same oscillation size.
Labels: Schematic / Time (s) / Level (units)
Remember: Here a change in mean makes the full record non-stationary.
Screen: Chart from 0 to 4 s and −1 to 3 units. Blue sine of amplitude 1 at 1 Hz, offset by 2 from 2 s onward. Orange brackets split at 2 s.
Steps: On arrival place the recording dot at (0 s, 0 units) and the orange brackets outside the plot. > Advance the dot over 4 s at one signal second per real second. At 2 s it jumps to 2 units, then continues oscillating. [Text 1] > Bring the orange brackets over the full 2 s spans and draw their mean lines to the right. Overlay equal height braces around the oscillations. [Text 2] [Remember]
Data: synthetic: sin(2πt) + 2 for t ≥ 2 s, otherwise sin(2πt)
Why here: A shared oscillation size isolates a single changing property, the mean level.
Talk: Each span contains exactly two cycles. | Measure height from each mean, which is why both amplitudes are 1. | A signal can also change in how fast it repeats.

## 13. `why-changing-frequency` topic 1, why, 1.5 min (ends at 18)
**Why learn changing frequencies? A neutron-star signal rose in pitch.**
Text: In 2017, as the GW170817 neutron stars spiralled together, LIGO saw the signal rise in frequency. / The rise was visible in displays from both LIGO detectors. / Follow frequency through time to see the upward sweep.
Labels: Schematic
Screen: Use a dark-blue inward arrow beside a two-lane detector display. Plot qualitative upward guides only, with no Hz axis or point samples.
Steps: At arrival put the two bright markers at the outer ends of a short orbital schematic. > Rotate the two markers around the centre and gradually bring them inward. Concurrently draw one schematic rising guide left to right. [Text 1] > Carry the guide cursor to the right on two linked strips labelled in the text as the two detectors. Do not imply their measured traces match. [Text 2] > Extend a horizontal time arrow beneath the guides and let the right endpoints hold their higher positions. [Text 3]
Data: E12 (schematic of reported result)
Why here: The order of the frequencies is part of the event.
Talk: The report is about gravitational waves from two neutron stars. | Pitch in the headline means frequency. The drawing is silent and qualitative. | To see how changing repetition makes a slope, follow a fan as it speeds up.

## 14. `changing-frequency-analogy` topic 1, analogy, 1.5 min (ends at 19.5)
**A fan passes the same mark faster as it speeds up.**
Text: Watch the stripe pass the mark. / The gaps between passes shrink.
Labels: Schematic / Fixed mark
Remember: A shorter gap between repeated events means faster repetition.
Screen: A blue fan has one orange blade stripe. The fixed black mark at twelve o’clock meets the stripe at 0, 2, 3 and 3.5 s.
Steps: At arrival align the stripe and mark with the fan beginning its first turn. > Turn clockwise through one smooth revolution in 2 s and briefly light the fixed mark on contact. [Text 1] > Turn twice more in 1 s and 0.5 s with rising speed. Add a small contact tick along a plain clock strip at each pass. [Text 2] [Remember]
Data: illustration
Why here: The stripe represents a repeating phase, its passes mark cycles and the gap is one cycle duration.
Talk: Track the stripe only. | We count one pass per turn even though several blades cross the mark. | An actual sound can contain several repeating components at once.

## 15. `changing-frequency-definition` topic 1, definition, 2 min (ends at 21.5)
**Shorter cycles give a higher local frequency.**
Text: Frequency f is cycles per second. / For a cycle of duration T, f ≈ 1 ÷ T. / From T = 2 s to 0.5 s, the rates rise from 0.5 Hz to 2 Hz.
Labels: Schematic / Cycle duration T
Remember: A cycle-based estimate is most useful when one component can be followed.
Screen: Use two separate blue cycle arcs on one clock strip, with orange brackets lasting 2 s and 0.5 s. Leave the middle pass from the analogy outside these brackets.
Steps: At arrival pin the first pass marker at the left end of the clock strip. > Draw the first arc from the first pass to the next one 2 s later. Trace the last arc over its 0.5 s span. [Text 1] > Grow orange brackets between each arc’s endpoints and guide the clock readings into the duration slot. [Text 2] > Send each computed rate back above its own arc. Hold both to compare fourfold change. [Text 3] [Remember]
Data: synthetic: cycle durations of 2 and 0.5 s
Why here: Connect changing frequency to a measurement students can calculate from the picture.
Talk: A whole cycle measures an average rate across that cycle. | With smoothly changing frequency, the value is an estimate near the interval. | Now follow a trace whose cycles tighten continuously.

## 16. `changing-frequency-signal` topic 1, signal, 1.5 min (ends at 23)
**A rising frequency squeezes peaks closer together.**
Text: The rate rises from 1 Hz to 3 Hz in 4 s. / The peak height stays at 1 unit.
Labels: Schematic / Time (s) / Level (units)
Remember: Peak spacing tracks cycle rate even when peak height is unchanged.
Screen: Blue plot y = cos(2π(t + t²/4)), 0–4 s, amplitude ±1. A small orange dot travels along the plotted trace as it grows.
Steps: At arrival park the dot at the first peak and leave the rest of the axis empty. > Move the dot through all 4 s in 4 s of playback. Pulse a small tick at each completed cycle. [Text 1] > Stretch a horizontal guide across the peaks at 1 unit and hold to distinguish rate from amplitude. [Text 2] [Remember]
Data: synthetic: y = cos(2π(t + t²/4)), t in seconds
Why here: Use the same visual role for the orange marker as the tracked stripe.
Talk: The start and end rates follow from differentiating the cycle count t + t²/4. | There are eight cycles over four seconds, even though the rate ranges from 1 to 3 Hz. | Now compare a changing rhythm with a bounded event that comes and goes.

## 17. `why-transient-events` topic 1, why, 1.5 min (ends at 24.5)
**Why learn transients? A landslide left a short seismic record.**
Text: Stations recorded the 2014 Oso landslide in Washington. / The report identifies one seismic subevent lasting about 2.5 minutes. / Mark when an event starts and ends to separate it from ongoing ground motion.
Labels: Schematic
Screen: Use the supplied report map if available. Beside it put an unscaled rail with one outlined interval for the reported subevent.
Steps: At arrival hold a locator over Oso and leave the recording rail empty. > Expand a hollow wavefront from the location to the nearby station region in one second, without mapping a real propagation time. [Text 1] > Move the rail cursor over a single subevent bracket. Freeze on the reported duration, with no larger event duration shown. [Text 2] > Extend the subevent bracket tips to the rail so that the interval edges stay easy to see. [Text 3]
Data: E13 (schematic of reported result)
Why here: A bounded seismic event invites a timing measurement.
Talk: The duration belongs to the longest-duration seismic signal discussed as a subevent. | The map and motion illustrate the link between ground motion and nearby stations. | Listen in your imagination to a bell that rings after one strike.

## 18. `transient-events-analogy` topic 1, analogy, 1.5 min (ends at 26)
**A struck bell rings and then fades.**
Text: The clapper strikes once. / The bell’s movement fades after the strike.
Labels: Schematic
Remember: An event can occupy a short interval before the background returns.
Screen: A grey bell and an orange clapper sit above a pale floor. Small blue rings are centred on the bell rim after contact.
Steps: At arrival hold the clapper left of the rim with the suspended bell still. > Swing the clapper through the arc until it contacts the rim, then let it rebound. [Text 1] > Vibrate the rim with decreasing amplitude over two seconds. Expand each circular ring outward from the rim and let it fade. [Text 2] [Remember]
Data: illustration
Why here: The strike represents onset, the shrinking motion the decay and the quiet bell the background.
Talk: Watch the clapper touch before the bell moves. | The sound of a real bell may last beyond what we can hear. | A signal measurement needs a stated rule to say when an event ends.

## 19. `transient-events-definition` topic 1, definition, 2 min (ends at 28)
**A transient is a brief change from the background.**
Text: Mark onset at 1 s and end at 2 s. / Duration = end time − onset time = 1 s.
Labels: Schematic / Time (s)
Remember: Duration depends on how you define the start and the end.
Screen: A blue pulse skirt spans above a grey reference at 0.2 units between 1 and 2 s. The chart covers 0–3 s and 0–1 unit.
Steps: At arrival set a blue trace point at the left end with the grey reference spanning the chart. > Move the point across the chart so it crosses the reference upward at 1 s and downward at 2 s. Pin an orange marker at each crossing. [Text 1] > Drop the orange markers to their times, carry 2 and 1 into the subtraction and return the duration as a bracket. [Text 2] [Remember]
Data: synthetic: triangular pulse with base 0.875–2.125 s and peak 1 at 1.5 s
Why here: Connect transient events to a measurement students can calculate from the picture.
Talk: This example defines the event as the portion above 0.2 units. | A new reference can move the two markers. | Now follow the bell onto a signal axis.

## 20. `transient-events-signal` topic 1, signal, 1.5 min (ends at 29.5)
**A brief ringing event stands out from ongoing motion.**
Text: The strike starts ringing at 1 s. / Its envelope drops below one quarter after 1 s.
Labels: Schematic / Time (s) / Level (units)
Remember: Use the envelope to describe how long oscillatory ringing stays prominent.
Screen: Grey chart 0–4 s, ±1 unit. At 1 s the moving blue dot starts a 6 Hz damped oscillation. Orange envelope halves every 0.5 s.
Steps: Hold the blue recording dot at (0, 0) with the bell suspended above the chart. > Advance to 1 s. As the clapper contacts the bell, begin drawing the blue oscillation from zero. [Text 1] > Draw the orange upper envelope with the trace until 4 s. At 2 s pin its crossing of the quarter-height guide and continue decay. [Text 2] [Remember]
Data: synthetic: zero before 1 s, then 2^(−2(t−1)) sin(12π(t−1))
Why here: The signal uses the same contact and decay roles as the bell scene.
Talk: The envelope gives the maximum scale of motion at each time. | In this example an amplitude-based rule can be applied to that envelope. | Now compare decay with a level change that remains.

## 21. `why-abrupt-jumps` topic 1, why, 1.5 min (ends at 31)
**Why learn sudden discontinuities? A grid fault broke the voltage pattern.**
Text: A 2007 study analysed a South African phase-to-ground fault recording sampled at 2.5 kHz. / The analysis split the recording at abrupt voltage changes using Haar wavelets. / Mark the jumps to separate periods of different grid behaviour.
Labels: Schematic
Screen: Use Figure 1(i) and its segmentation as the source visual, with a blue left-to-right read head. If schematic, use a neutral strip with no drawn voltages or timing.
Steps: At arrival park the head at the left of the source record and leave the boundary guides hidden. > Advance the head from the start of the record to its first reported boundary over one second. [Text 1] > Continue to the right edge. As the head reaches each published change, extend its boundary guide into the strip below. [Text 2] > Join the projected intervals with a baseline so adjacent spans remain visibly separated. [Text 3]
Data: E14 (schematic of reported result)
Why here: An abrupt boundary is a useful feature in its own right.
Talk: The 2007 paper gives the sampling rate. The recording date is unspecified. | The segmentation is the reported analysis. End on its published change marks. | Compare an abrupt change with a smooth change in the next picture.

## 22. `abrupt-jumps-analogy` topic 1, analogy, 1.5 min (ends at 32.5)
**A straightedge catches suddenly on a raised tile.**
Text: The straightedge glides along the first tile. / Its end rises at the raised edge.
Labels: Schematic / Raised edge
Remember: An abrupt edge separates two regions at a clear location.
Screen: Two flat grey tiles meet at a seam. The right tile is raised 2 cm. A blue probe with a rounded tip follows the tiles at constant horizontal speed.
Steps: At arrival place the probe 10 cm left of the seam with the tip touching the first tile. > Move it right at 5 cm per second until contact with the raised lip. [Text 1] > Let contact drive the tip up around the edge. Continue across the second tile at the new height. [Text 2] [Remember]
Data: illustration
Why here: Position along the tiles maps to time and probe height maps to the signal level.
Talk: The probe remains in contact with the tiles. | Its rounded tip takes a finite time to cross the seam. | An ideal signal jump assigns the transition to one instant.

## 23. `abrupt-jumps-definition` topic 1, definition, 2 min (ends at 34.5)
**A jump discontinuity changes level at one instant.**
Text: The levels just before and after differ. / Jump = after − before = 3 − 1 = 2 units.
Labels: Schematic / Before / After
Remember: Read the jump from the two levels next to the boundary.
Screen: Two blue horizontal segments at 1 and 3 units meet in time at 2 s. Open lower endpoint and filled upper endpoint. Axis range 0–4 s, 0–4 units.
Steps: At arrival put the moving dot on the lower segment at 0 s. > Advance to the open endpoint, then resume from the filled point above at the same time coordinate. [Text 1] > Lift the 3 and 1 level tags into the subtraction. Land the 2-unit result on an orange vertical brace at 2 s. [Text 2] [Remember]
Data: synthetic: 1 unit for t < 2 s, 3 units for t ≥ 2 s
Why here: Connect abrupt jumps to a measurement students can calculate from the picture.
Talk: Point out the open and filled endpoint conventions. | A sampled trace only brackets a transition between measurements. | The next record tests whether a sample difference always means a jump.

## 24. `abrupt-jumps-signal` topic 1, signal, 1.5 min (ends at 36)
**A sampled jump concentrates change between neighbours.**
Text: Both signals rise by 2 units. / The largest adjacent rise is 2 for the jump and 0.5 for the ramp.
Labels: Schematic / Time (s) / Level (units)
Remember: A large adjacent difference flags rapid change. Sampling and noise affect the reading.
Screen: Two vertically stacked axes, 0–6 s and 0–3 units. Blue step samples [1,1,1,3,3,3,3] and grey ramp [1,1,1.5,2,2.5,3,3].
Steps: At arrival put both recording heads at the first dots and the orange difference brackets outside the axes. > Advance both clocks at 1 s per playback second. Grow both records and finish at 3 units. [Text 1] > Move a two-sample bracket along each record. Hold at the blue 2-unit difference and highlight each grey 0.5-unit rise. [Text 2] [Remember]
Data: synthetic: two seven-sample sequences on the plotted axes
Why here: A comparison with a ramp shows why the total rise alone cannot identify the boundary.
Talk: Use the same sampling interval on both plots. | A large difference can also come from a steep smooth change or noise. | What happens to a boundary’s time if the whole record goes into one frequency summary?

## 25. `why-global-fourier` topic 1, why, 1.5 min (ends at 37.5)
**Why learn global Fourier limits? A quake study kept the event times.**
Text: A 2010 study examined seismic records including the 26 December 2004 Sumatra earthquake. / The study used wavelets to keep features tied to a time axis. / When the question is when, keep a time coordinate with each feature.
Labels: Schematic
Screen: Use the source time-scale panel for Sumatra with one dark time cursor, or a schematic empty grid with no fabricated analysis.
Steps: At arrival hold the read head at the left edge of the published seismic strip or its empty schematic rail. > Advance the head along the strip so the record is revealed left to right over two seconds. [Text 1] > Extend the same head vertically into the time-scale panel and continue moving the two highlights together. [Text 2] > Stop at the panel edge while the horizontal time axis stays visible beneath both plots. [Text 3]
Data: E15 (schematic of reported result)
Why here: Lead from a study that kept timing to the distinct question of what a global magnitude discards.
Talk: This slide uses the Sumatra example from the 2010 paper. | The claim about the whole-record magnitude is our teaching link. | A global summary can give identical answers for two differently timed events.

## 26. `global-fourier-analogy` topic 1, analogy, 1.5 min (ends at 39)
**An hourly tally hides when one visitor arrived.**
Text: The first visitor arrives early and the second arrives late. / Both hours end with the same tally.
Labels: Schematic / Early / Late
Remember: A total can stay the same when the order or timing changes.
Screen: Draw one small door above each of two hour-long clock strips. A blue visitor crosses at minute 10 in one scene and minute 50 in the other.
Steps: At arrival shut both doors and place the two clock hands at minute zero. > Advance both clock hands at 20 minutes per playback second. Let one foot cross the door at minute 10 and the other at minute 50. [Text 1] > On each crossing move one orange bead into its tally cup. Hold the two one-bead cups after minute 60. [Text 2] [Remember]
Data: illustration
Why here: The hour is the record, a visit is an event and the count illustrates a timing-blind summary.
Talk: Keep both clocks moving together. | The bead records how many arrivals completed. | Fourier magnitude holds more detail than a tally, but a time shift can leave it unchanged.

## 27. `global-fourier-definition` topic 1, definition, 2 min (ends at 41)
**The FFT quickly computes the Fourier values.**
Text: Fourier values give the strengths and phases of frequency components. / A sample of height 1 at time zero gives magnitude 1 in all four bins.
Labels: Schematic / Sample index / Frequency bin
Remember: The FFT computes the full Fourier values. A magnitude display drops their phase.
Screen: Upper rail has four sample slots n = 0,1,2,3 containing [1,0,0,0]. Below, four frequency-bin sockets k = 0,1,2,3 have grey wheels.
Steps: At arrival hold the blue read head before sample zero and leave the four frequency sockets empty. > March the read head across the four slots. The sole blue 1 contributes with a wheel angle of zero to each bin. Zeros send no contribution. [Text 1] > Add the contributions in each socket and raise an orange stem from zero to one in all four bins. [Text 2] [Remember]
Data: synthetic: four samples [1,0,0,0]
Why here: Connect global fourier to a measurement students can calculate from the picture.
Talk: FFT means fast Fourier transform. Each bin is an index for a frequency on the sampled grid. | Talk through the hand example as a DFT calculation. An FFT algorithm computes the same values efficiently. | Keep phase as the angle of a Fourier value. This next example compares just the magnitudes.

## 28. `global-fourier-signal` topic 1, signal, 1.5 min (ends at 42.5)
**A shifted pulse can keep the same Fourier magnitudes.**
Text: Move the pulse one sample later. / The four magnitudes remain 1.
Labels: Schematic / Sample index / Frequency bin
Remember: Filtering by magnitude alone cannot tell which of these two pulse positions occurred.
Screen: Two aligned displays. Blue rails A and B show [1,0,0,0] and [0,1,0,0]. Orange stems show unnormalised bin magnitudes at k = 0–3.
Steps: Hold the A rail at its original pulse position and show its reference spectrum. Leave the B rail at the same starting position. > Move the blue unit pulse in B from slot zero to one. Leave the A pulse stationary for comparison. [Text 1] > Rotate the four phase needles in B by 0, −90, −180 and −270 degrees respectively. Bring the magnitude overlay up beside A, with every stem still at 1. [Text 2] [Remember]
Data: synthetic: two four-sample unit pulses and their unnormalised DFTs
Why here: The adjacent rails prove a precise limitation without suggesting that the full transform destroys timing.
Talk: The exact result here follows because each Fourier value is a unit-length rotating vector. | The time shift is one circular sample shift for this four-sample record. | Retaining the full complex values allows reconstruction.

## 29. `whole-record-magnitude-limit` topic 1, limits, 1.5 min (ends at 44)
**Use a whole-record spectrum for overall frequency content.**
Text: A whole-record magnitude can show which frequencies are strong. / To locate a brief feature, calculate a result with its own time label.
Labels: Schematic / Whole record / Located feature
Remember: Use a global magnitude for overall content and a local analysis for event timing.
Screen: Plot a blue trace for 0–4 s with one 4 Hz cosine burst between 1 and 2 s. Below provide a global-frequency rail and a separate time-addressed output rail.
Steps: At arrival hold the blue recorder at 0 s and both output rails empty. > Run the recorder to 4 s in two playback seconds. Draw the burst only while its clock is between 1 and 2 s. > Extend a bracket over the whole record and move its calculated magnitude along the global output rail, leaving the time range attached to the input only. [Text 1] > Bring an orange frame across the burst and carry the frame centre with its result into the time-addressed rail. [Text 2] [Remember]
Data: synthetic: 4 Hz cosine gated to [1,2) s
Why here: Show the extra coordinate students must retain to answer a timing question.
Talk: The finite burst gives a band around 4 Hz. Avoid drawing a pure line. | A local frame is a simple way to retain the location of that feature. | Consider now the harder case where a short and a slow feature share a record.

## 30. `why-two-time-scales` topic 1, why, 1.5 min (ends at 45.5)
**Why learn two time scales? EEG labels paired spikes with slow waves.**
Text: In a Taiwan hospital dataset reported in 2013, neurologists marked 42 single spikes and 100 spikes with slow waves. / A useful description needs room for both the brief spike and its slower companion.
Labels: Schematic
Screen: Use two schematic EEG cut-outs, orange pointed peak alone above and orange peak followed by a broad blue deflection below. No measured axes.
Steps: At arrival hold both trace heads to the left with the count tags docked outside the plots. > Run the upper and lower heads on the same clock. Draw each orange spike as its head arrives, and let the lower head continue along the slower deflection. Bring the reported counts to the group ends. [Text 1] > Slide a narrow bracket over the lower spike and grow a separate broad bracket under the companion wave. [Text 2]
Data: E16 (schematic of reported result)
Why here: The reported EEG labels make the need for two durations concrete.
Talk: The numbers are counts in one dataset, not prevalence estimates. | The published detector is model-based. Our link is the need to preserve both shapes. | Use a familiar pair of motions to see why one interval may be too short or too long.

## 31. `different-time-scales-analogy` topic 1, analogy, 1.5 min (ends at 47)
**A bicycle hits a bump while climbing a long slope.**
Text: The wheel rises quickly over the bump. / The road keeps climbing long after the bump.
Labels: Schematic / Bump / Slope
Remember: A brief event and a gradual trend can both describe the same journey.
Screen: A blue bicycle rolls right along an 8 m shallow incline with an orange 0.4 m speed bump located around x = 3 m. A rider remains attached to the frame.
Steps: At arrival put the rear wheel at x = 0 with both wheels in contact. > Roll the bike uphill at roughly 1 m per playback second. As each wheel meets the bump, move its axle up along the outline and return it to the incline. [Text 1] > Continue climbing to the top. Draw a small bracket under the bump and a wide bracket along the uphill run. [Text 2] [Remember]
Data: illustration
Why here: Travel distance is elapsed time, the bump is the brief feature and the road grade is the slower one.
Talk: Watch the axles rise only after contact. | A vehicle has two axles and suspension, so the path is a picture of duration rather than a signal model. | Measure duration directly on the next slide.

## 32. `different-time-scales-definition` topic 1, definition, 2 min (ends at 49)
**Time scale describes how long a feature lasts.**
Text: Measure a representative duration for each feature. / A 2 s wave lasts 2 ÷ 0.1 = 20 times as long as a 0.1 s spike.
Labels: Schematic / Time (s) / Spike / Slow wave
Remember: Choose a measuring span that matches the feature you want to describe.
Screen: Stacks on a shared 0–2 s axis show an orange triangle supported on 0.9–1.0 s and one blue cycle on 0–2 s.
Steps: At arrival align both recording heads at left. No duration brackets are visible. > Run the heads at 1 s per playback second. Grow each bracket between the start and end of its own feature. [Text 1] > Bring 2 and 0.1 from the brackets into the division and return 20 to a brace linking the durations. [Text 2] [Remember]
Data: synthetic: one 0.1 s triangular pulse and one 2 s sine cycle
Why here: Connect different time scales to a measurement students can calculate from the picture.
Talk: A time scale may refer to duration or period depending on the feature. | A spike can be short without having a sustained periodic frequency. | The next trace combines the two features at one moment.

## 33. `different-time-scales-signal` topic 1, signal, 1.5 min (ends at 50.5)
**A spike and slow wave can share the same trace.**
Text: The slow wave lasts 2 s per cycle. / The spike fits inside a 0.1 s bracket.
Labels: Schematic / Time (s) / Level (units)
Remember: A short measuring span tracks the spike while a long span captures the slow cycle.
Screen: On a 0–4 s chart, ±3 units, plot x = sin(πt) plus a 2-unit triangular pulse on [1.95,2.05] s. Use blue recorder and orange pulse bracket.
Steps: At arrival put the blue read head at (0,0) on empty axes, with orange brackets docked above. > Trace to 2 s over two playback seconds. Show the wide blue bracket across 0–2 s once it is fully recorded. [Text 1] > Use a separately labelled time magnification of 1.85–2.15 s as the trace passes the spike. Continue to the end of the 4 s record and retain both duration brackets. [Text 2] [Remember]
Data: synthetic: sin(πt) + max(0, 2(1 − |t−2|/0.05))
Why here: The plot keeps one signal trace and two explicitly different duration measurements.
Talk: Each bracket is tied to the same source clock. | The zoom changes display scale only. | Start the fixed-window method by seeing how an analysis region can move along the record.

## 34. `why-sliding-frames` topic 1, why, 1.5 min (ends at 52)
**Why learn sliding windows? An EEG study analysed successive spans.**
Text: A 2014 EEG classification study used 2.9 s Gaussian windows with 40% overlap. / Its 40-patient dataset included seizure recordings. / Move the window to get a sequence of local measurements.
Labels: Schematic
Screen: Grey EEG time rail, 0–7 s for the schematic. No voltage axis. Blue Gaussian weighting frame has the study’s 2.9 s nominal span.
Steps: At arrival put the frame’s left edge at 0 s with an empty output row below. > Mark its 2.9 s span and advance it by 1.74 s twice in two seconds, using the reported overlap. Retain small ticks at the three frame centres. [Text 1] > Draw labelled scope beside the three centre ticks to connect the window scheme with the EEG dataset. [Text 2] > Move a single blue reader over the centre ticks and drop one neutral output token per frame, with no predicted label. [Text 3]
Data: E17 (schematic of reported result)
Why here: Sequential windows assign a location to each local calculation.
Talk: The frame envelope represents Gaussian weighting. The picture does not show a recorded EEG. | The nominal advance is 2.9 × (1 − 0.40) = 1.74 s. The schematic avoids assuming the hop rounded to an exact sample count. | Watch how a moving frame keeps track of its location.

## 35. `sliding-frames-analogy` topic 1, analogy, 1.5 min (ends at 53.5)
**A scanner reads a different strip as paper advances.**
Text: The slot keeps the same width. / The moving page brings a new strip under the slot.
Labels: Schematic / Reading slot
Remember: A fixed frame can read successive pieces of a longer record.
Screen: Dark scanner body and a blue paper sheet bearing three grey drawings. An orange bar highlights only the portion crossing the fixed reading slot.
Steps: At arrival grip the leading edge of the paper between two grey rollers. > Turn both rollers in opposite directions to draw the sheet in at 2 cm per playback second. The 2 cm slot stays fixed. [Text 1] > Continue past the first drawing until the next drawing passes the same slot. Keep the orange bar tied to the slot. [Text 2] [Remember]
Data: illustration
Why here: The sheet stands for the record, the slot for a window and the rollers for their relative advance.
Talk: Watch the page pass the slot. | The sheet moves while the slot stays fixed. In a plot we usually move the slot along the signal. | A digital calculation can also give different weights to samples inside the slot.

## 36. `sliding-frames-definition` topic 1, definition, 2 min (ends at 55.5)
**A sliding time window selects successive sample groups.**
Text: Keep four samples in each window. / Move by two samples from indices 0–3 to 2–5.
Labels: Schematic / Sample index
Remember: Each position gives a new group with its own time label.
Screen: Blue sample rail with n = 0–7. Orange frame fits four slots. Use unit weight inside the frame and zero weight outside for this example.
Steps: At arrival hold the orange frame at the left with its centre above 1.5. > Lower the frame onto the rail, marking four visible blue dots and dimming those outside. [Text 1] > Advance the frame two slots to the right over one second and transfer the selected indices to its new output tray. [Text 2] [Remember]
Data: synthetic: eight index positions, four-sample rectangle
Why here: Connect sliding frames to a measurement students can calculate from the picture.
Talk: Use zero-based indices for this slide. | At the end we can stop once no complete window fits. | The next plot ties these indices to seconds.

## 37. `sliding-frames-signal` topic 1, signal, 1.5 min (ends at 57)
**The moving frame samples different parts of the record.**
Text: Each frame spans 1 s. / Advancing by 0.5 s changes which part of the burst enters.
Labels: Schematic / Time (s) / Level (units)
Remember: The same burst can appear in several successive frames.
Screen: Blue signal on 0–3 s and ±1 unit, a 4 Hz sine gated to [1,2) s. Orange rectangular frame starts at [0,1) and advances to [0.5,1.5) then [1,2).
Steps: At arrival leave the frame at [0,1) on a blank axis with the blue read head at 0. > Draw the trace to 3 s in three playback seconds. Keep the orange frame fixed until the recording is complete. [Text 1] > Move the frame right by 0.5 s twice. Transfer only the part inside the frame into a small aligned reading strip below. [Text 2] [Remember]
Data: synthetic: sin(8πt) gated to [1,2) s
Why here: The frame shows data selection and gives the next slide something concrete to analyse.
Talk: The right edge of each interval is excluded. | The frame span and the amount of advance are separate choices. | Next turn each frame into a frequency measurement.

## 38. `why-local-frequency` topic 1, why, 1.5 min (ends at 58.5)
**Why learn local frequency analysis? GPS oscillations sped up.**
Text: A 2007 study of the 2004 Sumatra earthquake found oscillations in the north component of GPS motion at KRAW and WODZ from 1:33 UT for about 20 minutes. / Their frequency rose from 0.015 Hz to 0.035 Hz. / Measure frequency near each time to follow this rise.
Labels: Schematic
Screen: Blue time cursor crosses a 20 min schematic rail. Two endpoints on the frequency guide carry reported values. Omit intermediate values and any recorded GPS axis.
Steps: At arrival dock the cursor at 1:33 UT and leave the interior of the rail blank. > Run the cursor to the right along the 20 min rail over two seconds, leaving the station names at the start. [Text 1] > Move an orange guide from the lower frequency endpoint to the higher one. Use a dashed connection to avoid implying a measured trend shape. [Text 2] > Project time ticks directly downward at the two endpoints so their order is still visible. [Text 3]
Data: E18 (schematic of reported result)
Why here: The case motivates local measurements independently of the algorithm used to calculate them.
Talk: The oscillations are in the north component of position. | The paper uses a wavelet. The lesson now demonstrates another local method. | Count regular motion within a nearby span before turning it into a spectrum.

## 39. `local-fourier-analogy` topic 1, analogy, 1.5 min (ends at 60)
**A bike’s wheel count changes along its route.**
Text: A rider passes the first gate slowly. / At the next gate the wheel makes more turns in the same time.
Labels: Schematic / Equal viewing times
Remember: Local counts compare how fast a repeated motion occurs at different times.
Screen: A blue bike rolls right past a pair of orange viewing gates. One orange spoke marker flashes on alignment with a fixed spoke-angle tick.
Steps: At arrival place the bike left of the first gate with both wheels on the road. > Roll it past the first gate at one wheel turn per second. Show the stripe making two turns in a two-second gate clock. [Text 1] > Accelerate between gates by pedalling. At the second gate show four turns in an equal two seconds at twice the previous speed. [Text 2] [Remember]
Data: illustration
Why here: The two gate clocks stand for windows and the stripe count stands for a local frequency estimate.
Talk: The wheels turn because the bike moves without slipping. | The two gates use equal times, even though the bike covers more distance at higher speed. | A Fourier calculation can separate several rates in a single span.

## 40. `local-fourier-definition` topic 1, definition, 2 min (ends at 62)
**The STFT calculates a Fourier spectrum for each window.**
Text: STFT means Short-Time Fourier Transform. / Local frequency = cycles ÷ time for a steady tone. / Here 2 ÷ 2 s = 1 Hz, then 4 ÷ 2 s = 2 Hz.
Labels: Schematic / Time (s) / Frequency (Hz)
Remember: Keep the time label with each local Fourier result.
Screen: The blue tone runs for 4 s, 1 Hz then 2 Hz. A 2 s orange frame starts at [0,2) s and moves to [2,4) s. Two lower frequency plots have axes 0–4 Hz.
Steps: At arrival put the recorder and the orange frame at 0 s, with two empty stem plots below. > Run the recorder over the first two cycles. Move the frame’s samples into the first plot’s Fourier calculation and retain its centre time. [Text 1] > Carry the two cycle ticks and the 2 s bracket to the division. Raise the 1 Hz stem. [Text 2] > Advance the frame to the next two seconds. Count four cycles, repeat the division and grow the second stem at 2 Hz. [Text 3] [Remember]
Data: synthetic: Fs 8 Hz, cosine at 1 Hz on [0,2) s and at 2 Hz on [2,4) s
Why here: Connect local fourier to a measurement students can calculate from the picture.
Talk: Cycle counting checks the frequency for these isolated tones. The Fourier calculation gives the separate frequency values. | This example uses weights of one inside each frame. A taper can reduce contributions near its edges. | Plot both local spectra while keeping their time labels.

## 41. `local-fourier-signal` topic 1, signal, 1.5 min (ends at 63.5)
**Two local spectra show which tone came first.**
Text: The spectrum centred at 1 s peaks at 1 Hz. / The spectrum centred at 3 s peaks at 2 Hz.
Labels: Schematic / Centre time (s) / Frequency (Hz)
Remember: Local frequency results can distinguish the order of two tones.
Screen: One upper blue trace, two lower spectra stacked on phones. Orange frame 2 s. Use one-sided amplitude scaled by 2/16 at interior bins, with blue dot at each maximum.
Steps: At arrival put the read head at 0 s and leave the two output plots unfilled. > Record to 2 s, move the first frame down its orange connection and grow the 1 Hz amplitude stem to 1. [Text 1] > Continue to 4 s and move the second frame down its own connection. Grow the 2 Hz amplitude stem to 1. [Text 2] [Remember]
Data: synthetic: same two cosine frames and their one-sided amplitudes
Why here: A directly comparable pair of spectra turns the window definition into a reading skill.
Talk: Each span contains 16 samples at 8 Hz. | Frequency bins are spaced 0.5 Hz. | A frame that straddles the change can show evidence of both tones.

## 42. `why-window-size` topic 1, why, 1.5 min (ends at 65)
**Why learn window size? A vibration study needed square inputs.**
Text: A 2025 rotating-machinery study set the STFT window length empirically for vibration fault detection. / It produced 128 × 128 spectrograms. / Choose the span with the intended measurement and output in mind.
Labels: Schematic
Screen: Blue vibration record strip with an orange capture frame above an empty square data grid. Show shape only, with no fabricated colours, score, or comparison.
Steps: At arrival park the frame at the start of the raw-record strip and show an empty grid outline. > Move the selected frame along the strip. Keep its width constant and omit the unspecified length in the picture. [Text 1] > Transfer spectral columns into the outline, filling it left to right in two seconds. Pin one 128 tag above and one beside the grid. [Text 2] > Run a blue reader along a row and down a column to make the two dimensions clear. [Text 3]
Data: E19 (schematic of reported result)
Why here: Frame length can matter to the format of a model input as well as to the signal question.
Talk: The source says the choice was empirical. | Other settings also affect the size, including the advance and the transform size. | Next relate the span to both time and number of samples.

## 43. `frame-length-analogy` topic 1, analogy, 1.5 min (ends at 66.5)
**A wider inspection slot exposes more of a moving sheet.**
Text: A narrow slot shows one scratch clearly. / A wider slot keeps a long seam in view.
Labels: Schematic / Inspection slot
Remember: The feature’s extent helps determine how wide a view is useful.
Screen: Use the same blue sheet and grey rollers as before. A seam runs along 8 cm of sheet and a small orange scratch sits beside it. Orange shutters set the opening to 1 or 8 cm.
Steps: At arrival start the blue sheet at the first roller with shutters 1 cm apart. > Turn the rollers rightward at 2 cm per second. Pause when the narrow slot exposes the orange scratch. [Text 1] > Separate the shutters from 1 to 8 cm while the sheet continues to move. Stop as the entire seam enters view. [Text 2] [Remember]
Data: illustration
Why here: Width maps to window duration, and the scratch and seam represent features at two time scales.
Talk: Check that the shutters change the view while the paper continues independently. | A slot helps us picture duration. Frequency separation comes from analysing the values within that duration. | Now count how many samples fit in two different spans.

## 44. `frame-length-definition` topic 1, definition, 2 min (ends at 68.5)
**Window length gives the duration or number of samples.**
Text: N is sample count and fₛ is samples per second. / Time span = N ÷ fₛ. / At 8 samples/s, 8 samples span 1 s and 16 span 2 s.
Labels: Schematic / Time (s) / Samples
Remember: At a fixed sampling rate, twice as many samples give twice the window duration.
Screen: Blue sample rail 0–2 s with 16 dots at n/8 for n = 0–15. Orange frames with half-open endpoints span [0,1) and [0,2).
Steps: At arrival show an empty 0–2 s rail with an orange left edge anchored at zero. > Move a blue head right, depositing one dot every 0.125 s. Land the rate tag to the side of the rail. [Text 1] > Sweep the orange right edge to 1 s, then to 2 s. Send the counts and the fixed rate into the two divisions. [Text 2] > Return the resulting duration tags to their brackets and label the two right boundaries. [Text 3] [Remember]
Data: synthetic: regular sample times n/8 s
Why here: Connect frame length to a measurement students can calculate from the picture.
Talk: The interval from first to last sample is one sample period shorter than the frame span. | We keep the sample at the right endpoint for the next region. | Change the capture width on a signal with a gap between two bursts.

## 45. `frame-length-signal` topic 1, signal, 1.5 min (ends at 70)
**A longer window can include both short bursts.**
Text: The 1 s frame around 1 s captures one burst. / The 2 s frame around 1 s captures both.
Labels: Schematic / Time (s) / Level (units)
Remember: A result at one centre time can combine features from across the window.
Screen: Blue trace 0–3 s and ±1 unit. Two 4 Hz cosine bursts occupy [0.25,0.5) and [1.0,1.25) s. Orange frame changes from [0.5,1.5) to [0,2).
Steps: At arrival put the recorder at zero and dock both orange frame edges at 1 s. > Draw both bursts left to right, then move the edges apart to 0.5 s and 1.5 s. Copy just the second burst into the reading strip. [Text 1] > Expand the frame symmetrically to 0 and 2 s. Now copy both bursts into the same reading strip and retain one centre marker. [Text 2] [Remember]
Data: synthetic: 4 Hz cosine on the two specified gates
Why here: Show how the width affects which events contribute even when the centre stays fixed.
Talk: There is one centre time for each frame. | This illustrates capture. Later we compare the frequency detail produced by different durations. | The next choice determines how far the frame moves between analyses.

## 46. `why-window-overlap` topic 1, why, 1.5 min (ends at 71.5)
**Why learn window overlap? A bearing study reused samples.**
Text: A 2017 slew-bearing study displayed a 10 s vibration record using 2,048-sample windows and 256-sample advances. / That makes adjacent windows share 87.5% of their samples. / Overlap sets how closely successive results are placed in time.
Labels: Schematic
Screen: Blue sample strip from 0 to 2,304 sample boundaries, with two stacked orange frames and an orange hatched intersection. No invented vibration trace.
Steps: At arrival dock frame A with edges at 0 and 2,048. Hold frame B directly above until it moves. > Slide frame B right by 256 sample spacings while A stays put. Use a magnified view of one pair of frame edges if needed. [Text 1] > Drop the two inside-edge projections onto the common part of the rail. Fill the 1,792-sample intersection with diagonal hatching. [Text 2] > Send both frame centres down to headline-sized time-position ticks while the outlines stay fixed. [Text 3]
Data: E20 (schematic of reported result)
Why here: The settings yield directly calculable reuse between frames.
Talk: The 2017 paper reported these settings for a 10 s vibration example. | 87.5% is calculated from the reported window and advance. | The study displayed a result at these settings. Use the next example to compare the spacing of results.

## 47. `shared-samples-analogy` topic 1, analogy, 1.5 min (ends at 73)
**A photographer can keep the same doorway in two shots.**
Text: The camera takes a photo with the doorway near one edge. / A small turn keeps the doorway in the next view.
Labels: Schematic / Shared doorway
Remember: Small advances make consecutive views share more of the same material.
Screen: A blue tripod camera faces a wall segment. Two pale frames have orange borders. The orange doorway stands where the two camera views intersect.
Steps: At arrival point the camera left of centre and leave both photo outlines unexposed. > Open and close the shutter once. Project the first visible stretch of wall to the blue-edged photo. [Text 1] > Pivot the camera right slowly on its tripod, then expose the second photo. Keep the doorway at the same world position and project both rays into their photos. [Text 2] [Remember]
Data: illustration
Why here: The photos are windows, the fixed field width is window length and the amount of pivot is the advance.
Talk: The doorway stays put while its position in each photo changes. | Camera perspective can change with the view. Adjacent digital windows reuse the very same samples. | Count that reuse with two frames on one sample rail.

## 48. `shared-samples-definition` topic 1, definition, 2 min (ends at 75)
**Window overlap counts samples shared by adjacent windows.**
Text: Shared samples = window length − advance. / With length 8 and advance 2, overlap is 6 ÷ 8 = 75%.
Labels: Schematic / Sample index
Remember: With fixed length, a smaller advance produces more overlap.
Screen: Blue rail n = 0–9, upper frame A covers 0–7, lower frame B of equal width slides from 0–7 to 2–9. Shared dots gain orange outlines.
Steps: At arrival park two blue frame outlines directly over indices 0–7 on separate rows. > Move only the lower frame two slots right. Highlight the six projected indices 2–7 held by both frames. [Text 1] > Send the 6 shared dots into the numerator and all 8 positions of one frame into the denominator. Place 75% above the shared bracket. [Text 2] [Remember]
Data: synthetic: ten sample indices and two eight-sample frames
Why here: Connect shared samples to a measurement students can calculate from the picture.
Talk: Advance is also called hop size. | Use the width of one frame in the denominator. | Compare output times at the same length with two different advances.

## 49. `shared-samples-signal` topic 1, signal, 1.5 min (ends at 76.5)
**Overlap gives more frequent updates at the same window length.**
Text: With a 1 s window, moving by 1 s gives one result per second. / Moving by 0.25 s gives four results per second between record edges.
Labels: Schematic / Time (s) / Result centre
Remember: More overlap samples the display more often. The data span of each result stays the same.
Screen: Blue trace on 0–4 s, ±1 unit, with one orange 4 Hz cosine cycle on [1.25,1.5). Two frame lanes use 1 s rectangles. Their centre markers start at 0.5 s.
Steps: At arrival place both frames on [0,1) and mark the first centre in each result lane. > Draw the trace. Advance the upper frame through centres 1.5, 2.5 and 3.5 s, stamping a tick each time. [Text 1] > Send the lower frame through centres 0.75, 1.0 and every 0.25 s through 3.5 s. Keep the earlier marks and burst in view. [Text 2] [Remember]
Data: synthetic: unit 4 Hz cosine gated to [1.25, 1.5) s on a zero baseline
Why here: With length fixed, the smaller hop places the result centres closer together.
Talk: The result count in this finite record is four versus thirteen with complete windows. | Extra frames can share many samples and therefore need not supply independent observations. | Put each result’s frequency strengths above its centre time to make a single picture.

## 50. `why-time-frequency-map` topic 1, why, 1.5 min (ends at 78)
**Why learn time-frequency displays? A quake study compared bands.**
Text: A 2012 study analysed spectral energy from Station Nord, Greenland, to identify earthquakes. / Its rule required detections at about the same time in at least five of eight frequency bands. / Keep both coordinates to compare timing across the bands.
Labels: Schematic
Screen: Put a travelling time cursor over eight empty frequency strips. Use a separate orange gate marked by Text 2 for the rule, with no invented event detections.
Steps: At arrival keep all eight strips unmarked and park the cursor to the left. > Sweep the cursor right across all band strips together. Keep the station marker fixed above the signal input. [Text 1] > Extend a vertical common-time guide across the bands. Move the rule gate to the guide without marking any band as triggered. [Text 2] > Fan eight fine lines from the gate to the eight lanes to show where the rule reads its inputs. [Text 3]
Data: E21 (schematic of reported result)
Why here: The decision needs cross-band agreement around a common time.
Talk: The report analysed data recorded between July 2010 and March 2011. | Five of eight is the rule. The schematic deliberately shows no example alarm. | A time-frequency display gives each column one common time.

## 51. `time-frequency-map-analogy` topic 1, analogy, 1.5 min (ends at 79.5)
**A station board places each arrival in a time column.**
Text: The clock advances as trains arrive. / Each token goes in its train’s row and its arrival’s column.
Labels: Schematic / Clock / Train rows
Remember: One grid can preserve two coordinates for each observation.
Screen: Two trains on stacked tracks, orange and blue. A station board to the right has two labelled rows with clock columns for noon through 12:03.
Steps: At arrival set the station clock to noon and leave the grid empty. > Roll the blue train into the platform as the clock reaches 12:01. Brake to rest before its token moves to the blue row. [Text 1] > Roll the orange train in at 12:03. Transfer its token to the orange row below the 12:03 clock column. [Text 2] [Remember]
Data: illustration
Why here: Clock columns map to frame time and train rows to frequency bins. A train token maps to one observation in a cell.
Talk: The train must reach the platform before the board changes. | The board indicates a single arrival. A frequency bin can have a measured strength at each time. | Fill the next grid using that strength.

## 52. `time-frequency-map-definition` topic 1, definition, 2 min (ends at 81.5)
**A spectrogram shows local frequency strength over time.**
Text: Each column belongs to one time window. Each row is a frequency. / Here brightness uses power: magnitude 2 gives 2² = 4.
Labels: Schematic / Time (s) / Frequency (Hz) / Power
Remember: Read time across, frequency up and strength from the scale.
Screen: Grid at two centre times 1 and 3 s and two frequencies 1 and 2 Hz. Two side spectra have unnormalised magnitudes (2,1) and (1,2).
Steps: At arrival place the first spectrum left of the empty grid, aligned to the two frequency rows. > Move its two marks to the first time column, one at a time. Bring the second spectrum’s marks down the second column’s guide. [Text 1] > Send the 2 magnitude tag into a square operator and return 4 to the associated cell as a brightness sample and numeral. Leave the cells of power 1 lighter. [Text 2] [Remember]
Data: synthetic: four illustrative magnitude cells [2,1] then [1,2]
Why here: Connect time frequency map to a measurement students can calculate from the picture.
Talk: Our values illustrate the display calculation. A calibrated implementation can normalise the power. | The printed numbers keep the values readable without colour. | Now build the display from the two local tone frames.

## 53. `time-frequency-map-signal` topic 1, signal, 1.5 min (ends at 83)
**A frequency change moves the bright row between columns.**
Text: At 1 s, the 1 Hz cell is strongest. / At 3 s, the 2 Hz cell is strongest.
Labels: Schematic / Time (s) / Frequency (Hz) / Squared amplitude
Remember: A bright cell describes a frequency over its centred window.
Screen: Blue trace above a grid. Grid columns centred at 1 and 3 s. Frequency rows 0.5–3 Hz at 0.5 Hz. Draw dashed vertical time guides.
Steps: At arrival put the blue read head at zero and leave the grid unfilled. > Record the first two seconds. Transfer the orange frame along the 1 s time guide and fill the grid’s 1 Hz cell with value 1. [Text 1] > Record the next two seconds. Transfer its result down the 3 s guide and fill the 2 Hz cell with value 1, retaining the earlier column. [Text 2] [Remember]
Data: synthetic: Fs 8 Hz, consecutive 2 s cosine frames at 1 and 2 Hz
Why here: Link the earlier local spectra to the geometry and scale of the final plot.
Talk: Bright here means a large squared amplitude on our chosen scale. | Rectangular windows and exact bin alignment make the illustrated peaks clean. | A wider window changes what a single column can mix together.

## 54. `why-resolution` topic 1, why, 1.5 min (ends at 84.5)
**Why learn the resolution trade-off? A bird song needed a compromise.**
Text: Avisoft compared settings for a chaffinch recording and chose 324 Hz bandwidth with a 3 ms time constant. / The final change in pitch was visible and pitch measurements were still acceptable. / Choose settings for the timing and frequency details you need.
Labels: Schematic
Screen: Show Avisoft’s published chaffinch panels with one synchronous time cursor. If unavailable, use blank schematic lanes and draw no measured ridges.
Steps: At arrival hold the cursor at the left of the published comparison and keep the chosen panel’s outline neutral. > Sweep right through the comparison over two seconds. Trace the edge of the chosen panel when the cursor reaches its final element. [Text 1] > Follow the source ridge in that final element with a hollow marker. Keep the other published settings in view for comparison. [Text 2] > Bring two ruler guides to the chosen panel, one parallel to time and one parallel to frequency. [Text 3]
Data: E22 (schematic of reported result)
Why here: The manufacturer’s example makes the same measurement choice tangible without claiming universal settings.
Talk: Avisoft gives no recording place or year. Its Hamming example has 56 Hz bandwidth and an 18 ms time constant. | The selected flat-top setting also changed the window shape. The 324 Hz bandwidth and 3 ms time constant describe this setting. | Use an everyday comparison to understand why one viewing width cannot maximise both kinds of detail.

## 55. `resolution-analogy` topic 1, analogy, 1.5 min (ends at 86)
**A short look catches a turn and a long look compares speeds.**
Text: A short view shows which runner turns first. / A longer view makes a small speed difference easier to see.
Labels: Schematic / Short view / Long view
Remember: Short views distinguish nearby events. Long views make small rate differences easier to measure.
Screen: Two runners move left to right at 3 and 3.3 m/s on adjacent lanes. They turn at clock times 1.0 and 1.4 s in the timing replay. Use 0.5 and 2 s shutter durations.
Steps: At arrival show the two runners entering the straight and a blue viewing shutter closed at screen centre. > For the timing replay apply two 0.5 s views centred at 1.0 and 1.5 s. Each runner plants a foot before turning. Hold a small turn mark at the first view that sees the turn. [Text 1] > Reset to a separately labelled straight-run replay. Keep the shutters open for 2 s and extend two distance braces from the common start. [Text 2] [Remember]
Data: illustration
Why here: The viewing interval represents window length, turn times represent event times and speed represents frequency.
Talk: The turns and the rate comparison are separate replays. | Over half a second the straight-run distance difference is 0.15 m. Over two seconds it reaches 0.6 m. | The analogy ends at distance measurement. The DSP comparison uses frequency estimates from a finite window.

## 56. `resolution-definition` topic 1, definition, 2 min (ends at 88)
**The resolution trade-off links timing and frequency detail.**
Text: Resolution is the ability to separate nearby features. / For a rectangular window, frequency-bin spacing without padding is 1 ÷ duration. / 0.5 s gives 2 Hz spacing. 2 s gives 0.5 Hz.
Labels: Schematic / Duration (s) / Frequency (Hz)
Remember: Longer windows improve frequency separation in this comparison and spread timing over a wider span.
Screen: A frame expands along a 0–3 s time axis. Below it a blue frequency ruler 0–8 Hz adjusts its ticks. Fix the sample rate at 16 Hz.
Steps: At arrival put the orange frame edges side by side at 1 s with the ruler empty. > Open to [0.75,1.25) and trace its half-second width while two close event markers pass on the time axis. [Text 1] > Send 0.5 s into the division, and place ticks 2 Hz apart. Expand the frame to [0,2), then move the 2 s value into the duration slot. [Text 2] > Contract the tick spacing to 0.5 Hz as the longer time span holds both event markers in its interior. [Text 3] [Remember]
Data: synthetic: frame durations of 0.5 and 2 s at 16 Hz
Why here: Connect resolution to a measurement students can calculate from the picture.
Talk: Bin spacing is a grid property. Actual separation also depends on the window shape and signal. | Zero padding puts more points on the same spectral shape. It does not narrow that shape. | Now use one comparison designed for steady tones and one for very brief events.

## 57. `resolution-signal` topic 1, signal, 1.5 min (ends at 89.5)
**Longer frames separate nearby steady tones in this example.**
Text: A 0.5 s frame gives a broad feature around the tones. / A 2 s frame distinguishes the two frequencies near 4 and 5 Hz.
Labels: Schematic / Time (s) / Frequency (Hz)
Remember: Longer observation can make close frequencies easier to distinguish.
Screen: Trace of equal complex tones at 4 and 5 Hz, with real part shown above. Lower plot shows continuous frame spectrum 2–7 Hz, peak scale in units.
Steps: At arrival put the blue recorder at the start of the 2 s example and leave both spectra empty. > Trace 2 s of real part. Place a half-second rectangle centred at 1 s, and grow its spectrum from 2 to 7 Hz with a moving frequency cursor. [Text 1] > Expand the frame about 1 s to span 2 s. Grow the new spectrum from 2 to 7 Hz on the same axes. Mark the two peaks and keep the short-frame curve pale. [Text 2] [Remember]
Data: synthetic: z(t) = exp(i 8π(t−1)) + exp(i 10π(t−1)), rectangle centred at 1 s, magnitude divided by duration
Why here: Use a measured-width comparison of the same two tones with the same window shape.
Talk: A complex tone has an in-phase and quadrature component. We show the real part to keep the plot simple. | For this phase alignment the responses merge at 4.5 Hz in the short frame. The longer-frame peaks are near 3.94 and 5.06 Hz. | Run a separate pulse example to show the cost in timing.

## 58. `long-window-timing-limit` topic 1, limits, 2 min (ends at 91.5)
**Long windows can mix two events into one broad region.**
Text: Two pulses occur 1 s apart. / A 0.5 s frame gives two separated regions. A 2 s frame mixes them.
Labels: Schematic / Centre time (s) / Frame energy
Remember: Choose a duration for the detail you need. Reducing the hop alone keeps the same window width.
Screen: Two unit impulses at sample times 2 and 3 s on a 0–5 s axis. At 16 samples/s slide 8- and 32-sample rectangular frames at one sample per hop.
Steps: At arrival place both frames at the leftmost wholly contained position above a grey time rail. > Move both frame centres right together at 1 s per playback second. Trace energy 0, 1 or 2 as each frame passes over the pulses. [Text 1] > Hold at the completed traces. Use orange guides from the pulse times to the short-frame regions and hatch the joined long-frame region. [Text 2] [Remember]
Data: synthetic: 16 samples/s, unit impulses at samples 32 and 48, rectangular supports with 8 and 32 samples
Why here: The timing cost is visible with the same window widths as the tone comparison.
Talk: Energy here sums squared sample values within the window. | A unit pulse contributes one whenever it is in that frame. | This is a reason to compare widths when the same record contains features with very different durations.

## 59. `reading-a-spectrogram` topic 2, outline, 1 min (ends at 92.5)
**Reading a spectrogram**
Text: A spectrogram shows when each frequency is present and how strong it is. / Read onset, duration and band power from the picture before trusting a feature.
Screen: Blue outline panel with the approved take-home lines. An adjacent picture has an amber burst in a blue time–frequency grid. Keep the graph under the message on narrow screens.
Steps: On arrival, show the outline name, blue panel and graph with the amber burst. > Reveal the first take-home line beside the grid. [Text 1] > Reveal the second take-home line as the graph holds. [Text 2]
Data: illustration
Why here: The students see what they will read from the display before the first case.
Talk: We have built the display. Now we will read it. | Point left to right for when, then up the grid for frequency. | Finish by asking what number we could attach to a short patch.

## 60. `why-time-axis` topic 2, why, 1 min (ends at 93.5)
**Why learn the time axis? Japan’s ground motion peaked twice.**
Text: In Japan’s 2011 Tohoku-Oki earthquake, station MYG004 recorded two peaks. / They came about 50 s and 90 s into the record. / Use the horizontal axis to locate each peak.
Labels: Elapsed time (s)
Screen: Use the original E23 Figure 2A and 2C stacked, with existing axes and a shared blue cursor, and no redrawn data. Moves: the cursor advances right at 25 record seconds per screen second while the recorded trace draws behind it.
Steps: At arrival the cursor sits at the first plotted time, with the aligned panels and station named. [Text 1] > Run the reveal to the first peak near 50 s, then to the larger peak near 90 s. Stop briefly on each and pin amber markers on the waveform. [Text 2] > Drop thin guides from both peaks through their spectrogram columns to the same elapsed-time axis. Hold with both ticks outlined. [Text 3]
Data: E23
Why here: Reading the common time coordinate separates the two periods of strong motion.
Talk: The authors used the north–south component at MYG004. | Point to the peaks in acceleration and follow their times down to the spectrogram. | The second was larger at this station.

## 61. `ticket-time` topic 2, analogy, 1 min (ends at 94.5)
**Each stamp keeps its place on the moving strip.**
Text: The strip advances at a steady speed. / The second stamp lands farther along.
Labels: Schematic / Stamp head / Moving strip
Remember: Equal spaces along a time axis represent equal time intervals.
Screen: A grey strip feeds right to left below one fixed stamp head. A blue dot marks the starting edge. Moves: the feed advances one grid space per screen second, leftward.
Steps: On arrival the blue starting dot is under the retracted amber stamp head. > Feed two spaces over 2 s. Pause the feed while the head presses down and returns, leaving the first amber mark. [Text 1] > Feed one more space, then stop to stamp again. Hold the strip so both marks and the start dot can be compared. [Text 2] [Remember]
Data: illustration
Why here: The blue dot is time zero, equal strip distances are equal elapsed times, and each stamp is a feature.
Talk: Follow one point on the paper as the motor pulls it. | The drawing in the next slide keeps the paper order on a horizontal axis. | The stamped position is exact here. Analysis windows represent spans of time.

## 62. `time-axis-definition` topic 2, definition, 1.5 min (ends at 96)
**A spectrogram column is placed at its window centre.**
Text: The time axis locates each analysis window. / Centre = start + half the window length. / 2 s + 1 s = 3 s.
Labels: Schematic / Time (s) / Window centre
Remember: Read each column at the time printed on the horizontal axis.
Screen: One blue window of width 2 s sits above a grey 0–6 s ruler. The map below has the same time scale. Moves: the window glides right at 1 s of data per screen second.
Steps: At arrival the window spans 0–2 s. A small amber dot sits halfway across it. > Slide the window to 2–4 s in 2 s. The centre dot moves with the window and stays above 3 s. [Text 1] > Move copies of the 2 s left-edge value and 1 s half-width into the sum over 1 s. [Text 2] > Bring the 3 s result down to the centre of a blue column on the matching ruler. Hold it there. [Text 3] [Remember]
Data: illustration
Why here: Putting the calculated centre back on its column distinguishes the time stamp from either window edge.
Talk: We use centre timestamps throughout this topic. | Read the window edges on the upper ruler. | Check axis conventions when you open a different display.

## 63. `time-axis-signal` topic 2, signal, 1.5 min (ends at 97.5)
**Two identical bursts can occur at different times.**
Text: The earlier burst is centred at 1.5 s. / The later burst is centred at 4.5 s.
Labels: Simulated / Time (s) / Frequency (Hz)
Remember: Project a patch down to the time axis to read when it occurred.
Screen: Stack a blue waveform and STFT map, both 0–6 s. Waveform ±1 unit, map 0–8 Hz. Moves: an amber waveform tip advances right at 1 s of data per screen second.
Steps: At arrival the tip waits at 0 s above the empty map. > Draw to 2 s, advancing the blue analysis box each second. Place the first bright 2 Hz cell at its box centre, 1.5 s. [Text 1] > Continue to 6 s. When the box reaches 4–5 s, place the matching cell at 4.5 s and align both cells with amber guides. [Text 2] [Remember]
Data: synthetic: sample at 16 Hz, add unit 2 Hz cosines on [1,2) and [4,5) s, zero elsewhere. Rectangular 1 s frames, 1 s advance.
Why here: The two patches share a frequency row, so only the time coordinate separates them.
Talk: Track the amber tip until the first box fills. | The column is placed back at the centre of the completed box. | Next we will read the shared vertical position.

## 64. `why-frequency-axis` topic 2, why, 1 min (ends at 98.5)
**Why learn the frequency axis? A mine-blast line sat at 7 Hz.**
Text: Raspberry Shake’s 2025 guide shows a mine-blast recording. / Its 7 Hz line corresponded to about 0.143 s between detonations. / Read the line’s height to find the rate.
Labels: Frequency (Hz)
Screen: Use the original spectrogram panel from E24 Figure 14, retaining its axes. Moves: a narrow blue reading slit travels right across the chart in 3 screen seconds.
Steps: On arrival the full chart is dimmed, with the blue slit at the left edge and the source caption in view. [Text 1] > Advance the slit until it intersects the reported horizontal feature. Unmask the original pixels as it passes. [Text 2] > Send a short amber pointer left along the feature’s height until it meets the vertical scale at about 7 Hz. Hold. [Text 3]
Data: E24
Why here: The example attaches a rate to the vertical coordinate of a source feature.
Talk: The guide’s publication year is known. It does not give the recording date or location. | Read height in hertz. Seven cycles per second corresponds to one cycle in about 0.143 s. | The source interprets this feature in this record.

## 65. `wheel-rate` topic 2, analogy, 1 min (ends at 99.5)
**Faster turns lift the rate indicator.**
Text: Both wheels run for the same time. / The faster wheel places its marker higher.
Labels: Schematic / Slow wheel / Fast wheel
Remember: Higher rows represent faster cycles.
Screen: Two blue wheels with rim dots sit side by side. An amber marker for each runs in a common vertical slot. Moves: the wheels rotate clockwise at 1 and 2 turns per screen second.
Steps: On arrival both rim dots are at the top and both vertical markers rest at the base. > Start both wheels together. On every completed turn, the matching marker rises one notch. [Text 1] > At 1 s brake both wheels at their top marks. The slow marker holds one notch up and the fast marker two. [Text 2] [Remember]
Data: illustration
Why here: Turns per equal interval map to wave cycles per second, and height maps to the vertical frequency coordinate.
Talk: Watch the same spot on each wheel go round. | A wheel has one turning rate. A signal can contain several rates at once. | That is why a single time column can have several bright rows.

## 66. `frequency-axis-definition` topic 2, definition, 1.5 min (ends at 101)
**The vertical axis tells how fast a component repeats.**
Text: Frequency is cycles per second. / Frequency = cycle count ÷ time. / 4 cycles ÷ 2 s = 2 Hz.
Labels: Schematic / Frequency (Hz) / Cycle count
Remember: Trace horizontally from a feature to the frequency scale to read its rate.
Screen: Place a blue wheel left of a 0–4 Hz ruler. Four amber count pips sit in an empty counter lane. Moves: the wheel makes two clockwise turns per screen second.
Steps: On arrival the dot rests at the top of the wheel. The ruler marker is parked at 0. > Turn four revolutions in 2 s. Each completed revolution sends an amber pip into the counter lane. [Text 1] > Move the final count and elapsed time into the calculation positions, 4 above 2. [Text 2] > Move the result marker to 2 Hz on the vertical ruler and hold it there. [Text 3] [Remember]
Data: illustration
Why here: Counting turns within a fixed interval gives the hertz value that sets the marker’s vertical position.
Talk: A single turn is a complete cycle. | A hertz means one cycle each second. | A spectrogram labels frequency rows in the same unit.

## 67. `frequency-axis-signal` topic 2, signal, 1.5 min (ends at 102.5)
**Two rates occupy two different rows at the same time.**
Text: The blue component repeats at 2 Hz. / The amber component repeats at 5 Hz.
Labels: Simulated / Frequency (Hz) / Time (s)
Remember: Several frequency rows can be active in the same time column.
Screen: Stack component traces over one 0–8 Hz map. Traces cover 0–3 s and ±1 unit each. Moves: a cursor travels 1 s of data per screen second; rim dots move in phase with each trace.
Steps: On arrival both traces wait at their left ends, the map is empty, and the blue and amber cursors share time zero. > Run one second. Count two blue cycles at the leading point and connect the first map column’s lower peak to 2 Hz. [Text 1] > Continue running. At the next full frame, point from five amber cycles in the preceding second to the 5 Hz row. Hold the two row guides. [Text 2] [Remember]
Data: synthetic: x(t)=cos(2π·2t)+cos(2π·5t), sampled at 16 Hz; rectangular 1 s frames, 1 s advance.
Why here: Aligned complete cycles give two clean rows and distinguish vertical position from left-to-right timing.
Talk: The map comes from the sum of the two traces. | Count cycles in the same second for both. | The two bands stay level because both rates stay fixed.

## 68. `why-spectral-intensity` topic 2, why, 1 min (ends at 103.5)
**Why learn spectral intensity? Darker song units helped count whales.**
Text: In Bermuda recordings from 2018–2019, researchers estimated a minimum singer count. / Sound intensity helped alongside overlapping song units and phrases. / Read the shading to compare recorded strength.
Labels: Recorded song
Screen: Use the source’s Figure 2 upper greyscale panel for one multi-singer example. Keep its original time and frequency scales. Moves: a blue reading edge advances left to right in 3 screen seconds.
Steps: On arrival the chart is covered to the right of the reading edge. Keep the site and study period above the chart. [Text 1] > Run the edge across the panel. At an overlap shown in this source, outline one darker unit and one lighter one in amber. [Text 2] > Carry samples of the two observed shades down to a paired swatch below the chart. Keep the outlines linked to their source pixels. [Text 3]
Data: E25
Why here: The case calls for a strength comparison even when both features are already visible.
Talk: A hydrophone is an underwater microphone. | The researchers combined three cues. The result was a minimum count of simultaneous singers. | Figure 2 uses darker marks for stronger sound. Check each plot’s scale.

## 69. `lamp-exposure` topic 2, analogy, 1 min (ends at 104.5)
**A stronger lamp makes a darker mark.**
Text: Both lamps expose the paper for the same time. / The darker mark came from the stronger lamp.
Labels: Schematic / Same paper
Remember: Compare shades using the same intensity scale.
Screen: Two blue lamps face the same grey photosensitive strip from equal heights. The right lamp is stronger. Moves: a common shutter sweeps sideways in 1 s.
Steps: On arrival one shutter blocks both lamps and both strips are blank. > Open the shutter. The two spots darken together, the right spot darkening farther on the same scale. [Text 1] > Close both openings together and pull the paper forward 2 cm. It holds the two dried-in shades for comparison. [Text 2] [Remember]
Data: illustration
Why here: The two marks are cells, lamp strength is local signal strength, and darkness represents the chosen intensity scale.
Talk: Watch the shades change together. | Compare the spots only because the paper and exposure are shared. | A displayed spectrogram uses a numerical colour scale. Film chemistry is only the everyday comparison.

## 70. `spectral-intensity-definition` topic 2, definition, 1.5 min (ends at 106)
**A cell’s shade represents its local signal strength.**
Text: Here, spectral intensity is the squared magnitude in a cell. / Magnitude 2 gives 2² = 4. / Read 4 on the colour scale.
Labels: Schematic / Magnitude / Intensity scale
Remember: Use the colour scale to turn a shade into a strength value.
Screen: At left a blue magnitude bar has range 0–2. At right a grey-to-dark-blue scale runs from 0 to 4 beside one empty cell. Moves: the bar rises from 0 to 2 in 1 s.
Steps: At arrival the bar is down and the cell is light. > Raise the bar to 2. At each moment, update the cell by squaring the current height and following the fixed scale. [Text 1] > Move a copy of the final height into the square and place 4 next to the darkest swatch. [Text 2] > Move that swatch horizontally into the cell and hold it linked to the scale by a small amber line. [Text 3] [Remember]
Data: illustration
Why here: The bar and swatch map a coefficient magnitude to the shade used for one cell.
Talk: The magnitude comes from the STFT and is the size of its coefficient. | The scale here shows a linear squared magnitude, with no normalisation. | Some displays change the scale or use decibels. Read the legend first.

## 71. `spectral-intensity-signal` topic 2, signal, 1.5 min (ends at 107.5)
**A stronger tone darkens the same frequency row.**
Text: The 3 Hz cells have values 1 and 4. / The tone becomes stronger while its rate stays fixed.
Labels: Simulated / Time (s) / Intensity 0–4 / Frequency (Hz)
Remember: Changes in shade can occur at a fixed frequency.
Screen: Above a map with 0–2 s and 0–8 Hz axes, draw a blue 3 Hz trace on ±0.25 units. Moves: its amber tip advances 1 s of data per screen second.
Steps: On arrival the amber tip waits at 0 s with two empty columns below. > Draw the first 3 cycles in 1 s and fill the cell at 0.5 s, 3 Hz with shade 1. > Draw the next 3 cycles in 1 s at twice the amplitude. Fill the 3 Hz cell at 1.5 s with shade 4. [Text 1] > Sweep an amber guide across the two cells at 3 Hz and extend short links from their shades to the scale. [Text 2] [Remember]
Data: synthetic: x(t)=A cos(2π·3t) at 16 samples/s, A=0.125 on [0,1), 0.25 on [1,2). Rectangular 1 s frames, 1 s advance.
Why here: Students see strength change at fixed height and can connect the colours to numbers.
Talk: Both seconds contain exactly three cycles. | The raw positive-frequency magnitude is eight times the amplitude for each full frame here. | The signal amplitude doubles. Squaring the magnitude makes the value four times as large.

## 72. `why-frequency-variation` topic 2, why, 1 min (ends at 108.5)
**Why learn frequency variation? A structure’s vibration changed over time.**
Text: A 2025 lab study tested a structure with three degrees of freedom. / A wavelet display showed its vibration energy changing across times and frequencies. / Follow each frequency across time to see when it is strong.
Labels: Vibration record
Screen: Use the healthy ambient-vibration sensor S2 panel from E58 Figure 19, retaining its original axes and colour scale. Moves: a blue reading edge moves left to right across the destination panel in 4 screen seconds.
Steps: On arrival the case name and a small outline of the source panel are visible, with the reveal mask closed. [Text 1] > Move the edge across the original panel. At one location in the dominant band, the cursor samples the printed shade while the original pixels remain behind it. [Text 2] > Continue the edge rightward along the same band, sampling the original shades. Hold the full original panel so students can see the variation. [Text 3]
Data: E58
Why here: A frequency track can change in strength with time even when its height is stable.
Talk: The experiment was reported in 2025. Its recording dates are unstated. | The source display is from a continuous wavelet transform. The next examples use the STFT. | On this panel follow the energy over time. A moving ridge is a different kind of change.

## 73. `rising-pedal-rate` topic 2, analogy, 1 min (ends at 109.5)
**A cyclist’s wheel turns faster as the rider speeds up.**
Text: The wheel makes more turns in each equal interval. / The recorded rate moves upward.
Labels: Schematic / Wheel / Recorded rate
Remember: An upward track means higher frequencies later.
Screen: A blue bicycle rolls right on level ground. An amber rim dot tracks turns. The observer’s sheet has equal time columns and three turn-count rows. Moves: the wheel rolls without slipping, speeding smoothly.
Steps: On arrival the blue wheel is on the left and the observer’s sheet is blank. > Pedal through the first two seconds. Count the turns between successive bell ticks and mark a point on each column at its own count. [Text 1] > As the rider speeds up, continue counting for two equal intervals and put each point at the higher count. Hold the staircase of points. [Text 2] [Remember]
Data: illustration
Why here: The equal intervals map to frames, successive turn counts to estimated frequency, and point height to the strongest row.
Talk: Count turns in each interval while the wheels roll. | A vertical rise on the rate sheet means more turns in the same time. | A signal may show several strong rows. The bicycle gives only one turning rate.

## 74. `frequency-track-definition` topic 2, definition, 1.5 min (ends at 111)
**A frequency track follows a strong row across time.**
Text: A frequency track links strong rows from window to window. / Frequency change = later frequency − earlier frequency. / 4 Hz − 2 Hz = 2 Hz.
Labels: Schematic / Time (s) / Frequency (Hz)
Remember: Track height reports frequency, and shading reports strength.
Screen: A 0–3 s grid, 0–6 Hz, with three narrow blue spectra at 0.5, 1.5 and 2.5 s. Moves: an amber scanner crosses the columns at one column per second.
Steps: At arrival the first spectrum rests at 0.5 s, with its peak at 2 Hz. > Scan to 1.5 s and then 2.5 s, drawing each new spectrum with peaks at 3 and 4 Hz. Leave points and connect neighbouring peaks. [Text 1] > Carry 4 Hz and 2 Hz from the endpoints into the subtraction just above the grid. [Text 2] > Move the 2 Hz result onto a vertical bracket that spans the two peak heights. Keep the full track visible. [Text 3] [Remember]
Data: illustration
Why here: Joining peaks and then subtracting their heights gives a way to describe the change in a single component.
Talk: Use a track only where you can follow the same component. | The frequency change has a sign. This one rises by 2 Hz. | A weak patch or a crossing can make the link uncertain.

## 75. `frequency-track-signal` topic 2, signal, 1.5 min (ends at 112.5)
**More cycles per window move the strong row upward.**
Text: The first window contains two cycles. / The strong row rises from 2 Hz to 4 Hz.
Labels: Simulated / Time (s) / Frequency (Hz)
Remember: Compare strong-row heights in successive columns to read a change in frequency.
Screen: Stack waveform ±1 unit over map 0–6 Hz, sharing 0–3 s. Use blue cells and an amber trace tip. Moves: the tip advances right at 1 s of data per screen second.
Steps: On arrival the tip is at 0 s, with the initial 0–1 s frame outlined. > Advance to 1 s. On the second completed cycle, fill the 2 Hz cell at 0.5 s. [Text 1] > Advance to 3 s, with the blue frame moving once per second. Fill 3 Hz at 1.5 s and 4 Hz at 2.5 s. An amber guide joins the centres. [Text 2] [Remember]
Data: synthetic: concatenate three 1 s unit cosines at 2, 3, 4 Hz, each starting at phase zero and sampled at 16 Hz. Rectangular frames, 1 s advance.
Why here: Students can count the cycles that cause each row to light up.
Talk: More peaks in the same span indicate faster motion. | The connecting guide is a reading aid across three separate columns. | A real frequency drift can spread across neighbouring rows.

## 76. `why-transient-frequencies` topic 2, why, 1 min (ends at 113.5)
**Why learn transient frequency components? A brief arrival lit many rows.**
Text: A 2010 study found a brief arrival in an hour of acoustic data from a 1 lb explosion at Los Alamos. / The surface explosion was recorded 3.1 km away at LTT03. / Look for many active rows at one time.
Labels: Station LTT03
Screen: Use E27 Figure 7 with the scope restricted to the first event, preserving original axes and pixels near 0 s. Moves: a blue playhead runs right over the original excerpt in 3 screen seconds.
Steps: On arrival hold the aligned chart and time trace under a common mask. The cursor is at the left edge of the excerpt. [Text 1] > Sweep the cursor right, exposing the trace and map at the same time. Pause at the first arrival around the original 0 s marker. [Text 2] > Move an amber brace from the lower active rows to the upper active rows at that same time. Hold while the source excerpt remains visible. [Text 3]
Data: E27
Why here: The motivating signature is spread across frequencies at one time rather than sustained at one rate.
Talk: This is the first arrival in the original figure, centred on zero for display. | The spectrogram detector also made fewer false detections than the time-domain comparator in this test. | The display alone does not identify the source of every short sound.

## 77. `wooden-blocks` topic 2, analogy, 1 min (ends at 114.5)
**One passing bar can strike many blocks together.**
Text: One brief impact sets several blocks vibrating. / The blocks vibrate at different rates.
Labels: Schematic / High note / Low note
Remember: Several rates may begin together during one short event.
Screen: Three tuned wooden blocks sit high, middle and low on blue supports. Their contact faces line up vertically. Moves: a single felt-faced amber bar advances right at a steady approach speed, then retracts after contact.
Steps: On arrival the amber bar stands left of the three blocks, which are still. > Advance the bar to contact all three blocks together in 1 s, then let it rebound. The blocks begin vibrating together. [Text 1] > Let the vibrations decay, with the top block vibrating fastest and the bottom slowest. Hold the bar away after the motion dies down. [Text 2] [Remember]
Data: illustration
Why here: Simultaneous contact maps to one short event, each block’s resonance to a different frequency, and the common start to one time location.
Talk: Look for one contact and three responses. | Real blocks keep ringing. The mathematical impulse we use next is over in one sample. | A brief event can excite a range of rates.

## 78. `broadband-transient-definition` topic 2, definition, 1.5 min (ends at 116)
**A broadband transient is brief and spans many frequencies.**
Text: This transient is strong from 2 Hz to 6 Hz. / Frequency span = high edge − low edge. / 6 Hz − 2 Hz = 4 Hz.
Labels: Schematic / Frequency (Hz) / Time (s)
Remember: A short, wideband event can leave a near-vertical mark.
Screen: Illustrated 0–3 s grid with 0–8 Hz vertical axis and one amber column patch at 1.5 s between 2 and 6 Hz. Moves: a blue scan line advances right at 1 s of grid time per screen second.
Steps: At arrival the scan line waits at 0 s over a blank grid. > Sweep to 1.5 s, encountering the amber patch at just that time. Slide the ends of a bracket to the upper and lower edges. [Text 1] > Move the edge readings into the subtraction above the grid, 6 Hz first and 2 Hz second. [Text 2] > Return the 4 Hz result to the bracket while the blue line sweeps past the patch into the quiet right side. [Text 3] [Remember]
Data: illustration
Why here: The bracket measures frequency spread while the sweep keeps it tied to one short time.
Talk: Transient means short-lived. Broadband describes the span of frequencies. | Here we read the edges of an illustrated patch. On data, choose and state a strength rule for those edges. | The time and frequency scales tell different parts of the story.

## 79. `broadband-transient-signal` topic 2, signal, 1.5 min (ends at 117.5)
**A one-sample pulse lights every frequency row here.**
Text: One nonzero sample lands in the middle window. / Its squared magnitude is 16 in every row.
Labels: Simulated / Time (s) / Frequency (Hz) / Intensity 0–16
Remember: A wide mark in frequency can be very short in time.
Screen: Stack trace 0–4 units and spectrogram 0–8 Hz, sharing 0–3 s. Use amber for the single pulse, blue for the time cursor. Moves: the trace tip advances 1 s of data per screen second.
Steps: On arrival the cursor and trace tip are at zero, with an empty map. > Draw the first window at zero and then the amber pulse at 1.5 s. Return the tip to the baseline on the next sample. [Text 1] > At 2 s fill the middle STFT column from 0 to 8 Hz with the same shade. Advance to 3 s and leave the final column empty of strong cells. [Text 2] [Remember]
Data: synthetic: 48 samples at 16 Hz, item 24 in zero-based indexing equals 4 and all others are 0. Unnormalised rectangular 16-sample STFT, advance 16.
Why here: The simplest pulse makes the vertical signature without adding arbitrary frequency bands.
Talk: Each coefficient is the sample value times a complex number of magnitude one. | The mark is one plotted column wide even though the pulse is one sample. | A real pulse can have unequal energy across its different frequency rows.

## 80. `why-spectrogram-patterns` topic 2, why, 1 min (ends at 118.5)
**Why learn spectrogram patterns? A seismic peak helped tell events apart.**
Text: A 2017 study compared 2014 Arizona–New Mexico aftershocks with nearby mine blasts. / At station TUC, a 6–8 Hz peak marked the aftershocks’ shear waves in this sample. / Compare frequency patterns during the same part of each arrival.
Labels: Time–frequency spectra
Screen: Use two corresponding example panels from source Figures 3 and 4 with their original axes, the paper’s earthquake 2 and explosion 2. Moves: blue reading planes progress along the original time scales together in 3 screen seconds.
Steps: On arrival show both labelled panels with only their time origins exposed. [Text 1] > Move the blue planes forward through the original spectra to the shear-wave interval. Trace the reported earthquake peak near 6–8 Hz in amber. Keep the original blast spectrum visible. [Text 2] > Slide a linked outline along the 6–8 Hz band between the two original views, then hold on both aligned intervals. [Text 3]
Data: E28
Why here: The decision uses where in the arrival a frequency pattern occurs, and how the comparable part of the other record behaves.
Talk: A shear wave moves material sideways relative to its travel direction. | The earthquakes and mine blasts were selected from the same area. The 2014 date identifies the aftershock sequence. | The paper compares time-dependent spectra. The examples that follow teach related patterns in a spectrogram.

## 81. `paint-tracks` topic 2, analogy, 1 min (ends at 119.5)
**Three moving tools leave three different tracks.**
Text: A fixed narrow tip draws a level line. / A rising tip leaves a slope. A wide stamp leaves a stripe.
Labels: Schematic / Paper travel / Ink tools
Remember: Read a pattern’s direction along both axes before interpreting it.
Screen: A grey sheet feeds right to left past a fixed station. Mount a narrow blue pen that can slide up and an amber vertical ink stamp. Moves: the sheet feeds at one square per screen second between impressions.
Steps: On arrival the sheet waits in the feed rollers. Both tools are clear of the paper. > Lower the blue pen at the low row and feed two squares. Its fixed height leaves a level trace. [Text 1] > Feed two more squares while driving the pen higher. Lift it, stop the sheet, and press then lift the wide stamp across the rows at one column. [Text 2] [Remember]
Data: illustration
Why here: Paper travel maps to elapsed time, tool height to frequency, and the stamp width across rows to simultaneous frequencies.
Talk: Follow the contact point, first at fixed height, then while rising. | Now look at the short impression left across the rows. | Many physical sources can draw the same shape in a map.

## 82. `spectrogram-patterns-definition` topic 2, definition, 1.5 min (ends at 121)
**Spectrogram patterns show how frequency content changes.**
Text: A level line stays at one frequency. Its frequency change is 0 Hz. / A slope moves between frequencies. / A vertical stripe covers many frequencies at once.
Labels: Schematic / Time (s) / Frequency (Hz)
Remember: Shape describes signal behaviour. Use other evidence to identify its source.
Screen: Three compact strips share a 0–3 s grid and 0–6 Hz scale. A blue level trace lies at 2 Hz, a rising trace runs from 2 to 4 Hz, and an amber stripe stands at 1.5 s. Moves: a blue scan line moves right at 1 s of data per screen second.
Steps: On arrival all three start at time zero behind a common reveal edge. > Advance the top edge from 0 to 3 s. Move copies of the two 2 Hz readings into 2 − 2 = 0 Hz. [Text 1] > Replay the edge on the second strip. An amber marker moves from the 2 Hz start to the 4 Hz end as the slope draws. [Text 2] > Advance the bottom edge to 1.5 s and expose all the amber rows together. Resume the sweep to 3 s, then hold. [Text 3] [Remember]
Data: illustration
Why here: The shared grid makes three kinds of shape readable by comparing their directions.
Talk: Inspect left-to-right persistence first. | Then ask whether the active height changes. | Colours and pixel width depend on the analysis settings, so compare like displays.

## 83. `spectrogram-patterns-signal` topic 2, signal, 1.5 min (ends at 122.5)
**A tone, an impulse and a rate change leave different shapes.**
Text: A steady tone draws a level line. / A pulse makes a short stripe. / Successively faster tones step upward.
Labels: Simulated / Time (s) / Frequency (Hz)
Remember: Separate steady tones, short broadband events and changing rates by their shapes.
Screen: Stack a blue waveform, ±4 units, above a 0–8 Hz map with time 0–6 s. An amber trace tip leads the waveform. Moves: it advances 1 s of data per screen second, filling a map column only when its frame has been drawn.
Steps: On arrival the tip waits at 0 s over a blank map. All cells use one fixed scale. > Draw the first two seconds at 2 Hz. Fill the two aligned 2 Hz cells at 0.5 and 1.5 s. [Text 1] > Draw the third second, including one pulse at 2.5 s. When the frame fills, light the frequency rows together at 2.5 s. [Text 2] > Draw the final three seconds at 2, 3 and 4 Hz. Fill successively higher cells at 3.5, 4.5 and 5.5 s. [Text 3] [Remember]
Data: synthetic: 16 samples/s, unit cosines in 1 s frames, third frame is zero except a pulse of 4 at 2.5 s. Raw squared magnitude; rectangular 1 s frames, 1 s advance.
Why here: One source display gives three interpretable patterns on the same scale.
Talk: Read the shape from left to right. | The change here is stepped by design. | A fault, a normal switch, and a disturbance can all produce brief events. Here we describe the trace shape.

## 84. `rain-strip` topic 2, analogy, 1 min (ends at 123.5)
**A moving strip records when the rain starts and how it changes.**
Text: The first wet patch marks the start of the shower. / Compare the wetness of equal lengths of the same lane.
Labels: Schematic / Rain strip / Selected lane
Remember: Choose one band, then read its start, length and changes across time.
Screen: A wide grey moisture-sensitive strip feeds left to right beneath a two-lane rain gauge. A transparent amber guide brackets the near lane. Moves: the rollers advance the strip one interval per screen second.
Steps: On arrival dry paper sits below the gauge. The amber near-lane guide straddles one lane. > Advance the strip. Water starts falling as the third interval enters the gauge, darkening the near lane as it exits. [Text 1] > Continue the feed. The near lane receives less water over the next two intervals, then the drops stop as the sixth interval arrives. Hold the six intervals aligned. [Text 2] [Remember]
Data: illustration
Why here: Equal paper intervals map to equal analysis windows, the selected lane to a chosen band, and its wetness to band power.
Talk: Look for the first wet interval and the first dry one after it. | Compare equal intervals and stay in the same lane. | Water accumulates physically. The spectrogram calculates strength from samples inside each window.

## 85. `event-timing-definition` topic 2, definition, 1.5 min (ends at 125)
**Onset and duration describe when an event occurs.**
Text: Onset is the estimated start. Duration is how long the event lasts. / Duration = end time − onset time. / 5 s − 2 s = 3 s.
Labels: Schematic / Time (s) / Onset / End
Remember: Estimate duration by subtracting the chosen start time from the end time.
Screen: Blue row of six 1 s cells with edges 0 through 6 s. Cells spanning 2–5 s are amber when read. Moves: a blue edge sweeps right at one cell per screen second.
Steps: On arrival first show the 0–6 s ruler and empty window areas. The scan edge is at 0 s. > Advance the scan. At 2 s, the third cell lights amber and a bracket starts. At 5 s its right edge stops at the last amber boundary. [Text 1] > Move 5 s and 2 s into the subtraction over 1 s. [Text 2] > Carry the 3 s result onto the bracket and hold the two edges and three covered cells. [Text 3] [Remember]
Data: illustration
Why here: The bracket gives students a consistent convention for reading elapsed event time from a windowed grid.
Talk: We estimate by the outer edges of successive active cells with no overlap in this example. | Pick an activity rule before reading the start and end. | The computed duration is only as precise as the way we located the edges.

## 86. `band-power-definition` topic 2, definition, 1.5 min (ends at 126.5)
**Band power adds the strengths inside a chosen band.**
Text: Add linear power values within the selected band. / 0 + 4 + 0 = 4 units².
Labels: Schematic / Frequency rows / Band 3–5 Hz / One column
Remember: Compare band power across windows using the same bins and scale.
Screen: Show one 0–8 Hz map column with an amber bracket from 3 to 5 Hz inclusive. Blue cells in these rows hold 0, 4 and 0 units². Moves: an amber collector slides up one row per half second.
Steps: On arrival the collector is below the band and the bracket marks both inclusive edges. > Slide from the 3 Hz row to the 5 Hz row. Move a copy of each linear bin power into the accumulator as the collector touches it. [Text 1] > Let the accumulated values slide together into the sum, then move the result to the foot of the selected column. [Text 2] [Remember]
Data: illustration
Why here: Students see which values enter the sum and how it becomes one number per analysis window.
Talk: Use linear powers per frequency bin on one common normalisation. | For power density per hertz, multiply by the frequency-bin widths before adding. Convert from decibels first if needed. | Repeat the same selection and scale in every window.

## 87. `stft-burst-features` topic 2, signal, 1.5 min (ends at 128)
**One short burst yields a time span and a power trace.**
Text: The active cells span 2 to 5 s. Duration is about 3 s. / Band power goes 4 → 1 → 1 units² in the active windows.
Labels: Simulated / Time (s) / Frequency (Hz) / Band power (units²) / Active at ≥ 0.5 units²
Remember: Report the activity rule with onset, duration and band power.
Screen: Stack blue trace ±3 units, an amber-highlighted 3–5 Hz band on a 0–8 Hz map, and band power 0–4 units². All share 0–6 s. Moves: the trace tip advances 1 s of data per screen second and each completed column fills below.
Steps: On arrival the tip waits at 0 s. The band is outlined and no columns or power bars are visible. > Advance to 3 s, showing two quiet windows and then the first 4 Hz window. Put the first activity marker at its left edge, 2 s. > Continue to 6 s, closing the amber event bracket at 5 s after the first quiet frame confirms the end. The three active cells stay connected. [Text 1] > Sweep an amber pointer across the three active columns, carrying each band sum down to its aligned bar in sequence. [Text 2] [Remember]
Data: synthetic: 16 samples/s, rectangular 1 s STFT frames with 1 s advance. 4 Hz cosine amplitudes 0, 0, 2√2, √2, √2, 0 units. One-sided bin powers 2|X|²/16² away from DC and Nyquist.
Why here: Students get three reportable features from one display by following the same band across windows.
Talk: A completed column earns an activity mark if band power is at least 0.5 units². | The bracket spans the edges of active, non-overlapping windows. The power bars use their centre times. | The strongest window comes first. The other two are equally strong and weaker.

## 88. `stft-onset-resolution` topic 2, limits, 1.5 min (ends at 129.5)
**Two pulses inside one window can share one displayed time.**
Text: The pulses reach the sensor at 1.25 s and 1.75 s. / Both map to the column at 1.5 s. / The column gives a window-level estimate.
Labels: Simulated / Time (s) / Frequency (Hz) / Window 1–2 s
Remember: Event times read from the grid depend on the window and its advance.
Screen: Two stacked records share a 0–3 s ruler. Signals range 0–4 units, with blue and amber pulse markers. Maps range 0–8 Hz with a common intensity scale. Moves: a blue playback edge moves right at 1 s of data per screen second across both records.
Steps: On arrival the edge is at zero and the shared 1–2 s window is outlined over both maps. > Advance the two traces together. Blue pulse appears at 1.25 s as the tip passes it, then amber at 1.75 s on the other trace. [Text 1] > At the right window edge, fill both maps from 0 to 8 Hz at 1.5 s. Drop guides from the common frame centre through both maps. [Text 2] > Advance both traces together to 3 s and hold the guides, pulse markers and equal map columns for comparison. [Text 3] [Remember]
Data: synthetic: separate traces with one sample of height 4 at index 20 or 28, otherwise zero. Each is sampled at 16 Hz with non-overlapping rectangular 16-sample STFT frames.
Why here: The equal magnitudes follow exactly from changing only the position of an impulse within a rectangular frame. It makes the timing uncertainty visible.
Talk: The earlier and later pulses have the same height and occur within the same one-second frame. | Their coefficient phases differ. The spectrogram keeps the squared magnitudes. | A shorter window may help locate the event, at the expense of frequency detail.

## 89. `outline-wavelets` topic 3, outline, 1 min (ends at 130.5)
**Wavelets and multiresolution**
Text: A wavelet is scaled and translated; small scales locate fast change, large scales show slow trends. / Multiresolution analysis reads one signal at several time scales.
Screen: Use the approved blue outline panel. Highlight topic 3 with a drawing of short and long copies of one wave. Keep earlier cards fully visible and set future cards to 40% opacity.
Steps: On arrival, show the six roadmap cards and topic 3 take-home lines in the outline panel.
Data: illustration
Why here: Connect the fixed-window discussion to adjustable width and point students towards time-scale pictures.
Talk: Recall the fixed-window spectrogram. | Point to the two widths in the incoming card. | Ask what holding the shape and changing its width might reveal.

## 90. `wavelet-function-why` topic 3, why, 1 min (ends at 131.5)
**Why learn wavelet functions? Ricker images helped classify ECGs.**
Text: A 2024 MIT-BIH database study made ECG images with different functions. / Ricker images yielded 96.17% classification accuracy. / The function shapes what the image shows.
Labels: Schematic / ECG database / Ricker
Screen: At left a database cylinder, in the middle a Ricker shape (one crest and two flanking troughs), at right a closed image tile and a 0–100% horizontal outcome scale. Moves: one schematic processing path in three beats.
Steps: Hold on the database and leave the output scale empty. No traces or other scores are drawn. > Send one outline record tile from the database through the template slot; an image icon grows from left to right as the tile exits. [Text 1] > Grow a dark blue line from 0 to 96.17% along the outcome axis in one second and stop there. [Text 2] > Trace the Ricker outline from left trough through centre to right trough and hold the outcome fixed. [Text 3]
Data: E29
Why here: The template function is the variable that matters here because functions produced different inputs for the classifier.
Talk: Name the MIT-BIH arrhythmia database. | Point to the reported accuracy for this experiment. | Ask what makes a short pattern useful as a template.

## 91. `wavelet-function-analogy` topic 3, analogy, 1 min (ends at 132.5)
**A spring strip tests a small patch of floor.**
Text: Its two feet follow opposite sides of the step.
Labels: High tile / Low tile / Schematic
Remember: A short pattern with opposite signs can pick out a local change.
Screen: Side view of a spring strip with blue left foot and orange right foot, above one high tile followed by one low tile. The rest of the floor is level. Moves: lower the strip vertically and test the adjacent tile heights.
Steps: Hold the strip level a finger above the floor, feet straddling two tiles at equal height. > Lower it onto the high and low tiles in one second; the blue foot goes up as the orange foot drops into the step. [Text 1] > Slide the strip right onto two level tiles, keeping contact during the move; both feet return to equal height and stop. [Remember]
Data: illustration
Why here: The two feet represent the two signs of a short template. Bending draws attention to local contrast.
Talk: Watch the two feet at contact. | The strip touches just two tiles at a time. | A wavelet has signed weights instead of mechanical spring forces.

## 92. `wavelet-function-definition` topic 3, definition, 2 min (ends at 134.5)
**A wavelet is a local shape with zero mean.**
Text: Positive and negative areas balance. / With unit widths, +1 − 1 = 0.
Labels: Time / +1 / −1 / Schematic
Remember: Equal positive and negative areas cancel, so a constant input gives zero away from the record ends.
Screen: Draw ψ as a blue +1 rectangle for −1 ≤ t < 0 and an orange −1 rectangle for 0 ≤ t < 1, zero elsewhere. The horizontal axis is time in example units, from −2 to 2. Moves: signed areas sweep out together and cancel.
Steps: Show the axis and the two outlines with the time cursor parked at −1; leave both rectangles unfilled. > Run the cursor across both unit-width halves and fill the two signed areas; reveal the local zero-mean statement when both areas are visible. [Text 1] > Move +1 and −1 area tokens to opposite sides of the equation, briefly pair them and return a zero marker to the time baseline. [Text 2] [Remember]
Data: illustration
Why here: Start with exact signed areas so students can see what zero mean does before meeting a family of copies.
Talk: Point to the limited stretch where the shape differs from zero. | Name ψ as the wavelet shape. | A wavelet can also have smooth lobes and decaying tails.

## 93. `wavelet-function-signal` topic 3, signal, 1.5 min (ends at 136)
**A step responds where the template straddles it.**
Text: On the falling step the products add. / On the level stretch the products cancel.
Labels: Time, s / Input / Local score / Schematic
Remember: At a falling step, opposite input signs can make both wavelet contributions positive.
Screen: Top: input +1 before 2 s and −1 after, on 0–5 s. Bottom: unnormalised two-half template score, vertical range 0–2 for this traversal. Blue positive and orange negative halves span 1 s each. Moves: template centre sweeps from 2 to 4 s as its score is drawn below.
Steps: On arrival hold the template just above the trace with its centre at 2 s and the score line empty. > Lower the two halves into alignment with the input levels and draw the first point at 2 from the two unit positive contributions. [Text 1] > Sweep the centre to 4 s over two seconds, drawing 2(3−b) until b=3 and then zero; hold the zero line where both halves see −1. [Text 2] [Remember]
Data: synthetic: two-level step and rectangular wavelet
Why here: Students see why balance rejects a flat level and why the response has a location.
Talk: Point to the signs on both halves at 2 seconds. | Two negatives give a positive product in the right half. | Now keep the operation and ask what shape to copy.

## 94. `mother-wavelet-why` topic 3, why, 1 min (ends at 137)
**Why learn mother wavelets? Two templates matched one ECG differently.**
Text: A 2017 study compared shapes on apnea ECG a01m, scales 1–32. / The matching ratios were 0.9621 for Morlet and 0.0549 for Haar. / The starting shape affects the match.
Labels: Schematic / Same ECG / Matching ratio
Screen: One dataset tile above blue Morlet and orange Haar template slots, then a shared 0–1 horizontal bar axis. Moves: the same record feeds two template paths and the two reported scores grow.
Steps: Arrive on the record label and two empty parallel paths; the ratio axis is unmarked apart from its endpoints. > Send identical copies of the record tile into both paths in one second and hold them in the template slots. [Text 1] > Grow both bars from zero to their exact endpoints on the shared axis; print the ratios when the bars stop. [Text 2] > Return focus up the paths to the distinct blue and orange outlines while both bars stay fixed. [Text 3]
Data: E30
Why here: The comparison holds the record fixed and changes its template, exposing what mother wavelet means in practice.
Talk: The authors call this a collinearity ratio. | A higher number is a closer match by this study’s criterion. | Point back from the bars to the two starting shapes.

## 95. `mother-wavelet-analogy` topic 3, analogy, 1 min (ends at 138)
**One stamp leaves the same outline at each spot.**
Text: Each print comes from the same stamp.
Labels: Master stamp / Schematic
Remember: One starting shape gives a family of copies.
Screen: A blue two-lobed rubber stamp on a roller above a strip of paper with three unmarked positions. Moves: the roller advances from left to right, pressing one print at a time.
Steps: Park the stamp just above the first blank position with the blue outline visible in profile. > Roll the stamp onto the paper at the first position so the ink appears only where rubber meets paper. [Text 1] > Roll to the second and third positions in two seconds, leaving two more copies; lift off and hold all three prints. [Remember]
Data: illustration
Why here: The stamp is the starting shape, and its prints are copies at different positions.
Talk: Follow the point of contact. | Every outline came from one master. | Ink only adds a print. Wavelet copies are mathematical and have signed values.

## 96. `mother-wavelet-definition` topic 3, definition, 2 min (ends at 140)
**A mother wavelet is the shape we copy.**
Text: ψ is the starting shape. / At scale 1 and shift 0, the copy is ψ.
Labels: ψ: starting shape / Scale 1 / Shift 0 / Schematic
Remember: Changing the position or width makes a new copy of the same mother wavelet.
Screen: Top left a blue two-lobe trace ψ, bottom a registered copy slot on a matching time axis −2 to 2 in example units. Moves: transfer the curve as one object and align its midpoint and width.
Steps: The midpoint and ends of the blue master are visible, and the target axis below is empty. > Carry a pale blue duplicate down from the master and align its midpoint with zero, leaving the master fixed. [Text 1] > Carry the scale 1 and shift 0 settings to the target brackets; overlay the two outlines and hold their exact alignment. [Text 2] [Remember]
Data: illustration
Why here: The unchanged case gives a reference point before students meet adjusted width and position.
Talk: Name ψ aloud. | Point to the matching midpoint and width. | Next use the same master on different local patterns.

## 97. `mother-wavelet-signal` topic 3, signal, 1.5 min (ends at 141.5)
**The starting shape changes the local score.**
Text: This step gives the two-part shape a score of 2. / The three-part shape scores 0 here.
Labels: Time, s / Two-part shape / Three-part shape / Schematic
Remember: Even at equal scale and energy, wavelet shapes give different scores when their sign patterns differ.
Screen: Show a 0–4 s signal with four 1 s samples +1, +1, −1, −1. Compare unit-norm templates [1,1,−1,−1]/2 and [1,−1,−1,1]/2. Moves: cursor samples the four sign products in order on a fixed trace.
Steps: At arrival the four-level trace is blue and both template strips are parked above their four sample positions. > Lower the two-part strip first. Run the cursor across the cells to accumulate four products of +0.5 and stop its score at 2. [Text 1] > Lift that strip and lower the three-part strip to the same location. Replay the four cells with +0.5, −0.5, +0.5, −0.5 and hold at 0. [Text 2] [Remember]
Data: synthetic: four one-second samples, two unit-norm shape vectors
Why here: Holding position and norm fixed isolates what a change of shape can do to a coefficient.
Talk: The two shapes each have squared norm one. | The same signal and position are used twice. | This is one dot product comparison with no classification claim.

## 98. `scale-and-shift-why` topic 3, why, 1 min (ends at 142.5)
**Why learn scaling and translation? A seismic classifier used both.**
Text: A 2025 study analysed earthquake and noise recordings. / Five levels yielded 84 features per signal. / Width and position organise the local measurements.
Labels: Schematic / Seismic records / Five levels / Feature set
Screen: Left earthquake and noise record icons with no drawn traces, centre five nested bands, right a single feature bundle. Moves: one sheet docks in the bank, then a bracket spans the reported total.
Steps: Show the two record types at left and five empty positions in the centre; no event times appear. > Feed a record sheet into the centre; a width bracket opens one level at a time until all five are visible. [Text 1] > Gather the five level bands into one right-hand feature bundle; set its brace to 84 without assigning counts to individual levels. [Text 2] > Move the focus along a single band horizontally while its width holds; stop with width and position brackets both visible. [Text 3]
Data: E31
Why here: This case shows scale and shift organising the representation used before feature calculation.
Talk: The features came from several kinds of measurement. | The study defines integer indices for scale and translation. | The moving bracket is a diagram of the parameters, with no claim about which positions mattered.

## 99. `scale-and-shift-analogy` topic 3, analogy, 1 min (ends at 143.5)
**A divider can widen and move without doing both.**
Text: Open the legs to change width. / Move the hinge to change position.
Labels: Hinge / Schematic
Remember: Scale changes width. Translation moves the centre along time.
Screen: Side view of blue divider straddling a ruler. Tips begin at 1 and 3, hinge vertically above 2. Moves: widen about the fixed centre to tips 0 and 4, then carry right to tips 2 and 6.
Steps: Hold the divider at centre 2, with its two tips above 1 and 3 and ruler fixed. > Rotate both legs out equally over one second, keeping the hinge above 2, to put the tips at 0 and 4. [Text 1] > Slide the divider right across the ruler without moving either joint until tips are at 2 and 6; let it settle. [Text 2] [Remember]
Data: illustration
Why here: The leg spacing stands for time width, and the hinge location stands for the copy centre.
Talk: Watch what stays fixed during each movement. | The two settings can be chosen separately. | The divider only shows horizontal geometry, not amplitude.

## 100. `scale-and-shift-definition` topic 3, definition, 2 min (ends at 145.5)
**Scale sets width and translation sets centre.**
Text: In ψ((t−b)/a), t is time, a is scale and b is centre. / At a = 2 and b = 3 s, width doubles around 3 s.
Labels: Time, s / Original edges / New edges / Schematic
Remember: A scale of 2 doubles the duration. The shift sets the new centre.
Screen: Blue ψ shape has reference endpoints at −1 and 1 s. Show only horizontal geometry. Axis runs −2 to 6 s. Moves: double width about zero and move centre to 3 s so edges fall at 1 and 5 s.
Steps: Hold the outline at centre 0 and start with the endpoint markers tethered at −1 and 1 s. > Open the two endpoints symmetrically to −2 and 2 s in one second; move the width setting into the divisor a. [Text 1] > Translate the outline right by 3 s with ends fixed relative to its centre; send 3 s to b and highlight 1 and 5 s. [Text 2] [Remember]
Data: illustration
Why here: Two independent motions map directly to the two parameters without a normalisation formula yet.
Talk: Explain what the parentheses do to the horizontal argument. | Point to the new left and right endpoints. | The vertical normalisation comes with the transform definition.

## 101. `scale-and-shift-signal` topic 3, signal, 1.5 min (ends at 147)
**One shape can follow two widths at two times.**
Text: This copy centres at 3 s and spans 2 s. / At 8 s a doubled copy spans 4 s.
Labels: Time, s / Input / Template edges / Schematic
Remember: Use width to span an event and shift to place the copy at that event.
Screen: Input comprises two triangular lobes with heights 1 and 1 on a 0–11 s axis, one over 2–4 s and one over 6–10 s. A blue two-lobe outline stands above it with a span bracket. Moves: translate from 3 to 8 s first, then widen without moving centre.
Steps: At arrival draw the input from left to right with an orange recording tip, leaving both events fixed when the tip reaches 11 s. > Bring the blue span to 2–4 s and hold the centre at 3 s above the first lobe. [Text 1] > Slide the blue outline right to 8 s and widen about that centre until its edges are 6 and 10 s; keep the trace untouched. [Text 2] [Remember]
Slider: Mode buttons: Separate motions (default), Together. Each ends at centre 8 s and width 4 s.
Data: synthetic: two triangular events and one analysing outline
Why here: The two events make independent width and centre choices visible on one record.
Talk: These events illustrate width and location. | Matching duration alone leaves the actual coefficient undetermined. | Next compare what fast and slow activity ask of the template.

## 102. `small-and-large-scales-why` topic 3, why, 1 min (ends at 148)
**Why learn small and large scales? The strongest response shifted.**
Text: At California’s Wildlife site, researchers analysed 300 s of pore pressure at 5.7 m. / In the 4 April 2010 earthquake record, the strongest response shifted to smaller scales. / The change in scale shows a shift from slower to faster activity.
Labels: Schematic / Earlier / Later / Large → small
Screen: At left a schematic vertical sensor with a depth bracket, at right two ordinal scale lanes and an earlier-to-later arrow without ticks. Moves: a marker changes lanes in ordinal time; display no invented curve, coefficient or transition time.
Steps: Hold the ground cutaway with the sensor icon on the surface edge; the two ordered lanes are still blank. > Lower the icon on its fixed guide to the 5.7 m depth bracket, then trace the 300 s recording span on a separate strip. [Text 1] > Move the earlier response marker along the time arrow into the later smaller-scale lane; use a dashed connection without a timing scale. [Text 2] > Contract a width bracket beside the marker and let the marker hold on the small lane, beside its faster-motion icon. [Text 3]
Data: E32
Why here: The same field record demonstrates movement across ordered scales, the skill this item introduces.
Talk: The earthquake occurred in Baja California and the measurement shown was in California. | The marker shows the direction reported by the authors. | No exact transition time is given by this schematic.

## 103. `small-and-large-scales-analogy` topic 3, analogy, 1 min (ends at 149)
**Two rollers make marks at different spacings.**
Text: At the same speed, the narrow spacing makes more marks.
Labels: Close ribs / Wide ribs / Schematic
Remember: A compressed pattern changes faster than a stretched copy of the same shape.
Screen: A blue roller with 8 evenly spaced ribs above an orange roller of equal radius with 2 ribs. Both roll without slipping along separate parallel strips at one revolution per 2 s. Moves: paint touches paper only at rib contact.
Steps: Align the first rib of both rollers with the left edge of clean parallel paper strips. > Roll both equal distances in two seconds; each new mark forms only where the next rib passes through the contact point. [Text 1] > Hold the completed prints and sweep one ruler between successive marks in both rows; the blue interval stays shorter. [Remember]
Data: illustration
Why here: Rib spacing stands for the time between cycles inside a copy. The rate of marks is the counterpart of cycle rate.
Talk: Both rollers turn at the same speed. | The blue paper pattern repeats sooner. | Paper spacing stands for time here, and a roller makes a repetitive pattern.

## 104. `small-and-large-scales-definition` topic 3, definition, 2 min (ends at 151)
**Small scales fit shorter durations.**
Text: Copy width = scale × starting width. / A 2 s starting width becomes 1 s or 4 s.
Labels: Scale 0.5 / Scale 2 / Time, s / Schematic
Remember: Small scales inspect short intervals. Large scales inspect long intervals of the same signal.
Screen: Two blue copies share a centre at 3 s on parallel 0–6 s timelines. Both start with edges at 2 and 4 s. Moves: upper edges contract to 2.5 and 3.5 s, lower edges open to 1 and 5 s.
Steps: Hold both original widths with a single reference bracket spanning 2 to 4 s above them. > Contract the upper copy and expand the lower one simultaneously, anchored at 3 s; slide each scale badge into its multiplication slot. [Text 1] > Carry the new width results back to their brackets and hold both outlines. Point out the blue outline still has the same number of lobes. [Text 2] [Remember]
Data: illustration
Why here: This makes the numerical direction of scale visible and preserves the distinction from centre shift.
Talk: A scale is a relative width, with no unit in this example. | Read both durations off their brackets. | For one family the same shape has to fit into less or more time.

## 105. `small-and-large-scales-signal` topic 3, signal, 1.5 min (ends at 152.5)
**One trace can need both small and large scales.**
Text: The short copy spans two fast cycles. / The long copy spans two slow cycles.
Labels: Time, s / Scale 0.5 / Scale 2 / Schematic
Remember: Choose smaller scales for fast bursts and larger scales for slow cycles when the shape is suitable.
Screen: Input on 0–6 s consists of sin(4π(t−0.5)) during 0.5–1.5 s and sin(π(t−2)) during 2–6 s, zero elsewhere. Use a compact two-cycle pattern; short copy spans 1 s and long copy 4 s. Moves: record left to right at 2 s of data per second, then place each copy in turn.
Steps: Start with the input point at time zero and both coloured outlines parked above their slots. > Trace the first second-long burst; bring the blue short copy from above to span 0.5–1.5 s and align its two cycles. [Text 1] > Continue the trace into the longer burst; bring the orange copy down to span 2–6 s and hold the two matched durations. [Text 2] [Remember]
Data: synthetic: 1 s at 2 Hz and 4 s at 0.5 Hz
Why here: The two durations explain why an adjustable shape is useful on a mixed trace.
Talk: Count both pairs of cycles. | Here the scaling changes the duration and the internal rate together. | Next put a frequency number on that relationship.

## 106. `scale-frequency-why` topic 3, why, 1 min (ends at 153.5)
**Why learn scale and frequency? Sea records gave a frequency band.**
Text: The study examined a 200 s South China Sea recording from 22 May 2021. / Suspected P-wave power concentrated at scales 4–6, corresponding to 0.3–1.7 Hz. / Translate scale bands to hertz to interpret the event.
Labels: Schematic / Recording span / Scales 4–6 / 0.3–1.7 Hz
Screen: Stack a 200 s acquisition ruler, three adjacent scale bins and one frequency bracket. No drawn seismogram or individual scale-to-frequency endpoints. Moves: a cursor completes the acquisition span and a common brace maps the group to one band.
Steps: Start at the instrument icon with a blank 0–200 s strip and scale slots below. > Sweep the record bracket across 0–200 s and hold the time span beside the site and date. [Text 1] > Join the three highlighted scale slots with one brace then extend it to the frequency band as a single interval. [Text 2] > Let the lower band settle on its hertz axis while the group of top bins remains outlined. [Text 3]
Data: E33
Why here: This case needs a scale-to-frequency mapping to express the suspected signal in hertz.
Talk: The suspicion concerns P-waves in the analysed recording. | Those scale indices are specific to the study. | The diagram gives the reported range only, with no proposed conversion for individual scale numbers.

## 107. `scale-frequency-analogy` topic 3, analogy, 1 min (ends at 154.5)
**Wider road stripes arrive less often.**
Text: At one speed, doubling the spacing doubles the wait.
Labels: Fixed speed / Stripe crossing / Schematic
Remember: If the time between cycles doubles, the number of cycles per second halves.
Screen: Top-view cart with a front axle marker drives along two parallel example strips in sequence. Equally spaced crossings start 1 m apart and then 2 m apart. Moves: cart drives at 1 m/s in both passes and axle contact sends one tick to the clock.
Steps: Park the cart at the first stripe and align its axle line with the first clock tick. > Run three stripe gaps in the first strip and drop a clock tick at each axle crossing, one second apart. [Text 1] > Replay at the same speed on the wider strip; place the next clock tick after two seconds and hold the two gap arrows in view. [Remember]
Data: illustration
Why here: Stripe spacing stands for the period after stretching and axle ticks stand for successive cycles.
Talk: Keep watching the axle. | The speed stays fixed while the crossings spread out. | The road has distance units, whereas the analysing pattern has time units.

## 108. `scale-frequency-definition` topic 3, definition, 2 min (ends at 156.5)
**Scale converts to an approximate centre frequency.**
Text: f ≈ f₀/a. Here f₀ is the reference in hertz and a is scale. / At f₀ = 8 Hz and a = 2, f ≈ 4 Hz.
Labels: Reference period / Stretched period / Schematic
Remember: For one wavelet and sampling rate, doubling scale halves the approximate centre frequency.
Screen: An 8 Hz reference example sampled at 32 Hz: one 0.125 s centre-period bracket spans 4 samples. Its scaled counterpart spans 0.25 s and 8 samples. Moves: widen sample-aligned brackets and feed values into a divided frequency display.
Steps: Hold the reference wave and 4-sample bracket on a common time ruler from 0 to 0.5 s. > Draw the stretched wave from the same start as the bracket opens to 8 samples; place f₀ and a in the formula above the two brackets. [Text 1] > Send 8 Hz and 2 into the two slots, then attach the 4 Hz result to the longer bracket and hold the two periods. [Text 2] [Remember]
Data: illustration
Why here: Students can map scale into hertz while keeping the reference tied to the chosen shape and sampling.
Talk: The reference frequency depends on the wavelet and sampling interval. | Say centre frequency because the shape spans a band. | A level number from a discrete transform needs its own mapping.

## 109. `scale-frequency-signal` topic 3, signal, 1.5 min (ends at 158)
**A wider copy follows the lower-frequency burst.**
Text: Here scale 1 is centred near 8 Hz. / Here scale 4 is centred near 2 Hz.
Labels: Time, s / Frequency, Hz / Schematic
Remember: Convert scale to a frequency band using the calibration for that wavelet and sample rate.
Screen: Recorded-look trace from 0 to 3 s, with 8 Hz sine during 0–1 s, zero during 1–2 s, and 2 Hz sine during 2–3 s. Use the same 8 Hz reference and a three-cycle sketch. Moves: blue band centre moves down as the pattern width grows. This is a calibration overlay with no computed spectrum.
Steps: Begin left of the trace with the recording tip at time zero and a frequency marker parked off the axis. > Draw the 8 Hz burst left to right and align the reference copy inside it; the connected frequency marker lands at 8 Hz. [Text 1] > Draw through the gap to the 2 Hz burst while the copy widens by four; the connected marker slides to 2 Hz and holds there. [Text 2] [Remember]
Data: synthetic: two timed sine bursts with a calibrated template overlay
Why here: The same calibration carries into a signal and connects an axis in scale to a familiar unit.
Talk: The plotted burst rates were set by construction. | The marker is the predicted centre, not a measured maximum. | Ask what a wider view reveals and what timing detail it can lose.

## 110. `multiresolution-analysis-analogy` topic 3, analogy, 1 min (ends at 159)
**Grouping tiles changes which gaps stand out.**
Text: First look across the whole row. / Then lift the covers to see individual gaps.
Labels: Wide cover / Narrow cover / Schematic
Remember: At coarse resolution, one group hides differences that a finer view can reveal.
Screen: Four orange tiles sit on a rail at heights 2, 4, 6, 8 in schematic units. An overhead horizontal guide has a four-tile frame and two hinged half frames. Moves: the wide cover lowers to hide local differences, then folds up in halves to reveal the finer arrangement.
Steps: Hold above the rail with the four-tile frame raised and the two hinged halves joined. > Lower the wide frame over all four tiles; its single midpoint aligns between the middle two heights. [Text 1] > Fold the two halves outward and let two shorter frames settle over the pairs; then tilt one short frame up to reveal the two tiles inside it. [Text 2] [Remember]
Data: illustration
Why here: Frame width stands for the resolution level. Revealing more tiles restores the differences that a coarse view hides.
Talk: Look from the one grouping to the two smaller groups. | The frame does not perform arithmetic. | We will calculate what each coarse number keeps.

## 111. `multiresolution-analysis-definition` topic 3, definition, 2 min (ends at 161)
**Multiresolution analysis organises nested views.**
Text: Average pairs: (2 + 4)/2 = 3 and (6 + 8)/2 = 7. / Average those two: (3 + 7)/2 = 5.
Labels: Samples / Pair levels / Whole record / Schematic
Remember: Nested views keep the broad shape first and reveal smaller differences at finer levels.
Screen: Four equal-width blue bars on sample positions 0–3, heights 2, 4, 6, 8. Below are empty pair and whole-record strips on the same horizontal scale. Moves: bar tops travel along joiners down into two averages then into one.
Steps: Hold the original bar tops at their measured-in-example heights and leave empty positions below. > Draw horizontal connectors across each pair and move each pair’s two height tokens into an average; fill pair spans at 3 and 7. [Text 1] > Bring the two average tokens together in the bottom strip and draw 5 across all four positions; keep all three aligned views. [Text 2] [Remember]
Data: illustration
Why here: Pair averaging gives a small example of nested approximation spaces before the DWT topic.
Talk: Each pair contributes equally because the groups have equal size. | The finer view distinguishes samples within each group. | These averages illustrate one simple case of multiresolution analysis.

## 112. `multiresolution-analysis-signal` topic 3, signal, 1.5 min (ends at 162.5)
**Fine detail can vanish in a coarse view.**
Text: This four-sample average is 4. / The finest view keeps the peaks at 6.
Labels: Sample index / Four-sample view / Schematic
Remember: A flat coarse view can hide changing samples inside its groups.
Screen: Stair plot with eight samples at indices 0–7: [2,2,6,6,2,6,2,6]. Aligned detail strips show pair averages [2,6,4,4] and four-sample averages [4,4]. Moves: a common recording tip then grouping braces track each strip.
Steps: Trace the eight samples left to right in two seconds and hold the extrema at 2 and 6. > Sweep grouped brackets over pairs and fours, drawing the coarser traces only when each group closes; hold the lowest row flat at 4. [Text 1] > Move the pointer from a flat four-sample group back up to sample 5, where the fine view still rises to 6. [Text 2] [Remember]
Data: synthetic: eight known samples and nested Haar-style averages
Why here: Students can see exactly what averaging discards before interpreting a coarse representation.
Talk: Both groups of four have mean 4. | The first group changes once and the second alternates. | The original samples stay visible while their summaries are drawn.

## 113. `choose-wavelet-why` topic 3, why, 1 min (ends at 163.5)
**Why learn wavelet choice? Some settings lowered ECG quality.**
Text: A 2024 study added white noise to dry-electrode ECGs from 19 newborns. / At 30 dB input SNR, db1, db2 and db3 each lowered SNR for at least one ECG. / Test the wavelet choice on the signals you will use.
Labels: Schematic / Input SNR / db1 / db2 / db3 / Lower output SNR
Screen: Show a record stack, a 30 dB input reference and three horizontal condition lanes without an output-value axis. Moves: copies of the record stack enter the three settings, with each lane ending at the lower category.
Steps: Hold the dark record stack beside a separate striped added-noise tile; no ECG shape is drawn. > Slide the noise tile over the record stack to show the study’s test conditions and stop at the input reference. [Text 1] > Send copies into the three setting lanes and bend each output arrow towards the lower-SNR category; use no output tick or common failed-record identity. [Text 2] > Keep the three arrows fixed while moving the focus back to the selectable wavelet names at the lane entrances. [Text 3]
Data: E2
Why here: The outcome depended on selecting the wavelet family member in a single test setting.
Talk: SNR is signal-to-noise ratio. | White noise was added to recorded ECGs. | The reported failures need not all refer to the same newborn.

## 114. `choose-wavelet-analogy` topic 3, analogy, 1 min (ends at 164.5)
**A camera lens serves a particular view.**
Text: Turn the ring to change what fills the frame.
Labels: Wide view / Close view / Schematic
Remember: Choose the analysing shape for the feature you want to see.
Screen: A fixed camera faces a patterned wall and one tile on it. A blue zoom ring turns, the glass moves along the optical axis, and the dark framing guides narrow around the tile. Moves: one smooth zoom in and a return.
Steps: Hold the camera fixed with the ring at wide and the frame including the entire patterned wall. > Turn the ring a quarter-turn in one second; move the lens group along its barrel and narrow the framed area to the single tile. [Text 1] > Turn the ring back smoothly and restore the wider view so the wall pattern reads again. [Remember]
Data: illustration
Why here: Lens choice maps to template choice and the target view maps to the signal feature of interest.
Talk: Choosing a wavelet is like choosing a camera lens. Start with a standard one. | Ask which information the closer view helps you see. | A wavelet scores a signed shape, while the lens changes the optical view.

## 115. `choose-wavelet-definition` topic 3, definition, 2 min (ends at 166.5)
**Different wavelet families suit different tasks.**
Text: Morlet is a trial choice for oscillation maps. / Try db4 or Symlets for impulses, and Haar for a first calculation. / Haar score: (3 − 1)/√2 = √2.
Labels: Morlet / db4 / Symlet / Haar / Schematic
Remember: Start with a wavelet suited to the task and compare against a simple baseline.
Screen: At left four wavelet silhouettes, with db4 and sym4 compact shapes sourced from their standard filters or marked schematic here. Right: compact sinusoid, brief impulse, and two equal-width bars. Moves: each silhouette sweeps into the target lane it is being offered for; only Haar is scored.
Steps: Hold on the source silhouettes; draw a dotted guide around each target with the names parked at left. > Slide the Morlet silhouette along the sinusoid lane until its central oscillations align with the example burst. [Text 1] > Move db4 and sym4 over the impulse lane, and hold their silhouettes alongside the pulse. [Text 2] > Tuck a Haar pair over [3,1] and move the signed heights into the normalised difference. Land √2 beside the pair. [Text 3] [Remember]
Data: illustration
Why here: These are reasonable starts for different tasks and the Haar calculation provides a transparent signed comparison.
Talk: Name Symlets as the sym family and sym4 as one member. | For normalised Haar the pair weights are +1/√2 and −1/√2. | These are trial choices to evaluate on the record.

## 116. `choose-wavelet-signal` topic 3, signal, 1.5 min (ends at 168)
**A short pulse and an oscillation pose different tasks.**
Text: Track the oscillation across several cycles. / Compare candidate shapes near the short pulse.
Labels: Time, s / Oscillatory burst / Brief pulse / Schematic
Remember: Pick a criterion tied to the feature, such as timing repeatability for brief impacts.
Screen: One 0–4 s plot at 32 samples/s: a 4 Hz sine supported on [0.5,1.5) s, plus a one-sample pulse of height 2 at 3 s. Below, matching template silhouettes. Moves: recording point starts at 0, then a Morlet outline and a compact db4 or sym4 outline translate to their intended features.
Steps: Hold the trace empty with the recording point at 0 and the candidate outlines below their start slots. > Draw the oscillation and slide a Morlet outline towards 1 s so several template cycles sit within the burst. [Text 1] > Continue to the one-sample pulse, then sweep the selected compact candidate towards 3 s and hold both locations. No uncomputed score is drawn. [Text 2] [Remember]
Slider: Mode buttons: db4 (default), sym4. Swap the short candidate outline only.
Data: synthetic: four-cycle sinusoidal burst and a single-sample pulse
Why here: Showing the two signal targets connects selection to what is actually in the record.
Talk: Morlet is a common starting point for a visual scalogram. | db4 or a Symlet can be tried for impulsive detail. | Compare timing and repeatability before choosing.

## 117. `choose-wavelet-limits` topic 3, limits, 2 min (ends at 170)
**A local score depends on the chosen template.**
Text: A falling pair [3, 1] gives a Haar score of √2. / A flat pair [2, 2] gives 0.
Labels: Sample index / Haar score / Schematic
Remember: A weak score can come from the signal, the wavelet shape or where the copy was placed.
Screen: Two two-sample strips with bars [3,1] and [2,2], both mean 2. One blue-orange Haar pair repeats over each; lower score axis runs 0–2. Moves: contacts sample bars in order and builds the signed result.
Steps: Park the Haar template midway between the equal-mean strips and leave the score axis blank. > Lower the template onto the falling pair; turn 3 and −1 into a result bar at √2 after the common division. [Text 1] > Carry it without changing shape to the flat pair; equal signed contributions cancel and the second score marker stays at zero. [Text 2] [Remember]
Data: synthetic: two sample pairs with equal mean
Why here: The signed comparison is interpretable, but lack of a response in one template can reflect the feature it tests.
Talk: Students can verify both results mentally. | The averaging result is 2 in each strip. | In practice verify whether a low score reflects absence, shape mismatch or placement.

## 118. `continuous-wavelet-why` topic 3, why, 1 min (ends at 171)
**Why learn continuous scale and shift? A seabed study used both.**
Text: A 2025 marine study used wavelets to examine sub-bottom profiler returns. / The profiler source was nominally centred at 400 Hz. / Changing scale and position shows which bands appear at which times.
Labels: Schematic / Profiler / Seabed / Scale / Time
Screen: Top a Bubble Pulser symbol above a seabed line; below a blank sampled recording strip and an analysing outline. Moves: show one outgoing and returning pulse schematically, with no plotted return value, travel time, depth estimate or detection.
Steps: Hold the profiler above the seabed cross-section and leave the schematic processing strip below inactive. > Send one outline pulse down to the interface and the reflected front back to the receiver over one schematic beat; advance the input strip without drawing a measured return. [Text 1] > At fixed width, translate the analysing outline along the completed strip to one position. Trace a line from the source icon to its nominal 400 Hz annotation as the copy docks. [Text 2] > Park the outline at one time and widen it smoothly to span another band. Hold both independent parameter guides. [Text 3]
Data: E59
Why here: The marine example makes scale and shift two useful independent coordinates of the same analysis.
Talk: 400 Hz is a nominal source centre frequency. | The paper uses frequency bands and time positions to examine recorded returns. | This scene shows the analysis geometry, with no survey trace or depth.

## 119. `continuous-wavelet-analogy` topic 3, analogy, 1 min (ends at 172)
**A scanner can move between marked positions.**
Text: Glide along the page or turn the dial to change width.
Labels: Scanner head / Width dial / Schematic
Remember: Position and width can vary independently, even between marked settings.
Screen: Side view of a document scanner head above a ruled page with short and long marks. A blue light aperture has movable shutters. Moves: head glides continuously from left to right, and the two shutters can slide continuously apart.
Steps: Start over the first mark with narrow aperture and show the rail ticks along the paper. > Glide to a point between two rail ticks in one second and stop with the aperture unchanged. [Text 1] > Stay between the ticks and turn the dial, sliding both shutters outward to an intermediate width before stopping. [Remember]
Data: illustration
Why here: The rail represents shift and the two shutters represent scale, each adjustable between ticks.
Talk: Watch the position at the half tick. | Width can change while the head stays put. | A scanner sees light. The transform combines signed or complex products.

## 120. `continuous-wavelet-definition` topic 3, definition, 2 min (ends at 174)
**The continuous wavelet transform varies width and centre.**
Text: CWT adds local products: W(a,b) = ∫ x(t)ψ*((t−b)/a) dt / √a. / For two 1 s halves at scale 1: 1 + 1 = 2.
Labels: x: input / a: scale / b: centre / t: time / *: conjugate / Schematic
Remember: CWT measures local agreement at many widths and times.
Screen: Use real ψ(t) = +1 on [−1,0) and −1 on [0,1), zero elsewhere; time is in seconds. x=+1 before 4 s and −1 after; a=1, b=4 s, range 1–7 s. Place the formal typeset W(a,b)=∫ x(t)ψ*((t−b)/a)dt/√a with the first line of slide text when the product areas are filled. The star marks complex conjugation; it leaves this real shape unchanged. Moves: the copy seats on x and the signed product areas sum.
Steps: Park the blue-orange copy above the step and leave the product pane empty, with time ticks at 3, 4 and 5 s. > Lower the copy into registration with the trace; sweep a cursor through the two halves to fill positive products on both. [Text 1] > Move the two areas, 1 and 1, into the sum; send their coefficient 2 to the marked coordinate (a=1, b=4 s) and hold. [Text 2] [Remember]
Data: illustration
Why here: One coefficient supplies a numerical meaning for the operation before the two-dimensional representation appears.
Talk: Explain that dt turns the sum into an area for continuous time. | The factor 1/√a keeps the copy’s energy consistent as width changes. | Read the formula over the drawing. The star has no effect on this real example.

## 121. `continuous-wavelet-signal` topic 3, signal, 1.5 min (ends at 175.5)
**A sliding copy measures the fall at several widths.**
Text: At scale 1 the score falls from 2 to 0 in 1 s. / At scale 4 it falls from 4 to 3 over the same shift.
Labels: Time, s / Scale 1 / Scale 4 / Schematic
Remember: The continuous transform allows intermediate shifts and widths. A computed plot samples those settings.
Screen: Input on 0–10 s is +1 before 4 s, −1 after. Signed step wavelet ψ has support [−1,1); use scaled amplitude 1/√a. Beneath, coefficient axes cover b=4–5 s and W=0–4. Moves: blue and orange copies sweep the same 1 s with their scores traced in turn.
Steps: On arrival record the step with a moving tip, then hold its full trace and both parked copy outlines. > Seat scale 1 at centre 4 s, then glide to 5 s over one second while its lower trace moves linearly from 2 to 0. [Text 1] > Reset the scan centre to 4 s; repeat with scale 4 and append the orange line from 4 to 3, holding both curves for comparison. [Text 2] [Remember]
Slider: Shift slider: 4–5 s, start 4 s. Scale slider: 1–4, start 1. Update copy and coefficient together.
Data: synthetic: analytic CWT of a falling step on 0–10 s
Why here: Students follow the coefficient for non-integer shifts and see the effect of using a different width at the same time.
Talk: The square-root factor halves the scale-4 template amplitude. | Between the displayed ticks the coefficient moves continuously. | Computers evaluate a finite set of shifts and scales.

## 122. `local-signal-features-why` topic 3, why, 1 min (ends at 176.5)
**Why learn local signal features? Wavelet peaks marked EEG features.**
Text: A 2014 EEG study used local highs and lows in wavelet maps to flag peaks or oscillations. / It tested recorded EEG from 14 healthy participants. / A local extreme points to a time and scale to inspect.
Labels: Schematic / Recorded EEG / Wavelet map / Local extreme
Screen: Left a head and electrode icon, right a schematic map frame with no timing ticks. Show one unnumbered signed region and a marker without giving an observed time or sign from a participant. Moves: send an EEG record into the map view and track a neighbourhood into its centre.
Steps: Hold the electrode icon in place and leave the map frame empty before the method starts. > Send an outline record into the processing slot; let an illustrative map region grow inside its frame around an unnumbered marker. [Text 1] > Move the neighbourhood ring inward over the marker and leave the participant count beside the input icon. [Text 2] > Extend two guide lines from the marker to the unnumbered axes and hold them. [Text 3]
Data: E35
Why here: Local extrema are the actual cues the study uses, and the coordinates explain what students will read next.
Talk: EEG is a recording of electrical activity from the scalp. | The method tested candidate extrema for significance. | The drawn region is a schematic location, with no value from a participant.

## 123. `local-signal-features-analogy` topic 3, analogy, 1 min (ends at 177.5)
**Feeling a bump means comparing nearby points.**
Text: The follower climbs, then comes down.
Labels: Follower / Schematic
Remember: A local high or low stands out against neighbouring values.
Screen: A grey wheeled follower runs over a single low blue hump in a track. Its top pointer slides in a vertical guide above the axle. Moves: roll from flat approach to crest then back down under continuous contact.
Steps: Park the follower on level track just before the rising part with its height pointer at baseline. > Roll to the crest in one second; the pointer rises with the axle and pauses at its highest point. [Text 1] > Roll beyond the crest until the track levels; retain a small mark at the crest height above the track. [Remember]
Data: illustration
Why here: Follower position stands for shift and axle height stands for the local coefficient at one scale.
Talk: Ask which nearby positions establish the high point. | The crest belongs to a small neighbourhood. | A coefficient map can have lows as well as highs and also has a scale axis.

## 124. `local-signal-features-definition` topic 3, definition, 2 min (ends at 179.5)
**A local extreme stands out among nearby values.**
Text: At this scale, 2 exceeds the scores 1 and 1 on either side. / The middle time is a feature candidate.
Labels: Time, s / W: coefficient / Schematic
Remember: A local extreme gives a candidate location. Check nearby scales and the original trace.
Screen: Draw one three-point coefficient row at times 3.5, 4, 4.5 s, heights 1, 2, 1. Thin neighbour brackets with directional arrows flank the middle point. Moves: a comparison cradle rolls across all three points and returns to the middle.
Steps: Leave the row unfilled except for its axes and the comparison cradle at 3.5 s. > Fill the three values as the cradle sweeps right; move the three height tokens to a common level ruler to compare them. [Text 1] > Retract the ruler and take the higher value back to its coordinate at 4 s; pin the time with a guide to the baseline. [Text 2] [Remember]
Data: illustration
Why here: A three-point comparison makes a neighbourhood test concrete and keeps a candidate separate from a diagnosis.
Talk: The slope changes sign across the middle. | A local low uses the reverse comparison. | This is a time-direction example at one scale. A map can also compare across scales.

## 125. `local-signal-features-signal` topic 3, signal, 1.5 min (ends at 181)
**A local peak can locate a falling edge.**
Text: At scale 1, the positive peak lines up with 4 s. / A broader copy spreads the response in time.
Labels: Time, s / Input step / Local score / Schematic
Remember: Use the peak position to suggest a time and the response width to judge timing precision.
Screen: Same documented falling step, 0–10 s, same two-half ψ and amplitude 1/√a. Lower score plot over b=1–7 s. Moves: overlay generates W=2 max(0,a−|b−4|)/√a at scale 1 then scale 2, staying inside the record.
Steps: Trace the input to 10 s with the step at 4 s; park the template at centre 2 s for the next pass. > Sweep the scale-1 copy across 2–6 s; draw a triangular score with 3 and 5 s zeros and height 2 at 4 s; snap a guide to the step. [Text 1] > Sweep scale 2 across 2–6 s; draw the wider triangle, with zeros at 2 and 6 s and height 2√2 at 4 s. [Text 2] [Remember]
Data: synthetic: analytic two-scale CWT of a falling step
Why here: The signal demonstrates alignment with a real feature in an analytic example, including the change of precision with width.
Talk: The local positive response comes from this orientation of the two lobes. | Flipping the step flips the sign for this wavelet. | A normalisation across scale may affect which response appears largest.

## 126. `wavelet-scalogram-why` topic 3, why, 1 min (ends at 182)
**Why learn scalograms? A motor study used wavelet images.**
Text: In 2023, researchers combined wavelet images from vibration sensors with a neural network. / They used two test platforms: a motor and a rotor. / An image keeps the location and scale of signal features.
Labels: Schematic / Motor test / Rotor test / Sensor images / Network
Screen: Place schematic motor and rotor test stand silhouettes on the left, two generic sensor-image frames and a network icon on the right. The frames are ordinal processing symbols with no colour values or fabricated measured features. Moves: each rig turns in place, then its record is routed through the diagram.
Steps: Hold both rig silhouettes with visible shafts and no diagnostic result drawn. > Turn each shaft one schematic revolution and move blank image frames from the sensor path to the network input. [Text 1] > Bring the two rig silhouettes under a brace labelled as test platforms, leaving the image frames associated with the sensor path. [Text 2] > Sweep a time pointer and width bracket across the face of a single frame without filling it; hold the link to the network. [Text 3]
Data: E8
Why here: This study used vibration image representations and gives a concrete reason to learn how a time-scale image keeps information.
Talk: The published abstract describes test rigs. | Two means the two kinds of test platform. | The network does not announce a class in the schematic.

## 127. `wavelet-scalogram-analogy` topic 3, analogy, 1 min (ends at 183)
**A bulb grid keeps brightness at each position.**
Text: Brighter bulbs carry a stronger reading.
Labels: Columns / Rows / Schematic
Remember: A grid can show how strength varies across two coordinates.
Screen: A vertical grid of lamps has two columns and two rows with a driving contact head and patch leads. Moves: the contact head traverses a row, shifts upward and scans the other row; lamps stay at the set brightness.
Steps: Park the contact head beside the lower-left lamp with all lamps dark and the first row at eye level. > Sweep the lower row to the right; one lamp lights strongly as soon as the moving contact reaches it, and its neighbour lights weakly. [Text 1] > Raise the head to the top row and scan back across it; two more bulbs take their own brightness while the lower row holds. [Remember]
Data: illustration
Why here: Columns stand for times, rows for scales, and brightness for score magnitude squared.
Talk: The head visits one row at a time so students see what accumulates. | There is no motion inside the finished pattern. | Lamps are a picture of computed cells, not a measurement device here.

## 128. `wavelet-scalogram-definition` topic 3, definition, 2 min (ends at 185)
**A wavelet scalogram shows squared coefficient size.**
Text: At each time and scale, intensity = |W|². / A coefficient of −2 or +2 gives intensity 4.
Labels: Time, s / Scale / W: coefficient / Intensity / Schematic
Remember: A squared-magnitude scalogram keeps strength and location while discarding coefficient sign or phase.
Screen: A source row contains two teaching values −2 and +2 at 1 and 2 s, same scale 1. A two-cell image shares these coordinates with a 0–4 intensity key. Moves: signed tokens move from their coordinate along a magnitude-and-square path back into the corresponding image cell.
Steps: Show the two signed positions with the blue token below zero and orange token above, and the two image cells empty. > Pull the two tokens to their distance of 2 from zero, then route them through the square operation to the common intensity level 4. [Text 1] > Drop both intensity tokens into their original coordinate cells; both fill to the same dark tone and hold including numeric labels. [Text 2] [Remember]
Data: illustration
Why here: The conversion from signed or complex coefficient to image intensity explains why the picture cannot recover sign.
Talk: W is the coefficient at that location. | The vertical coordinate is scale, while darkness encodes a third value. | Some software displays magnitude or logarithmic colour, so read the legend.

## 129. `wavelet-scalogram-signal` topic 3, signal, 1.5 min (ends at 186.5)
**Each scalogram cell has one time and scale.**
Text: At 4 s, the two scales give intensities 4 and 16. / At 5 s, they give 0 and 9.
Labels: Time, s / Scale / Intensity / Schematic
Remember: Read time and scale from position, then read coefficient strength from the legend.
Screen: Use the previous falling step and exactly four cells: columns b=4,5 s and scale rows a=1,4. Single fixed light-to-dark 0–16 key with printed values. Moves: input trace finishes, then the blue-orange copy scores one column before advancing to the next.
Steps: Record to 10 s with the input tip and hold the trace above the four empty registered cells. > Seat copies at 4 s one after the other; move coefficients 2 and 4 through the square operation into their cells as 4 and 16. [Text 1] > Move the centre to 5 s and fill that column from 0 and 3 before holding the completed grid. [Text 2] [Remember]
Data: synthetic: four analytic squared CWT coefficients for a falling step
Why here: This turns earlier CWT values into a picture that is reproducible cell by cell.
Talk: Read the left column as two widths at one time. | Read the top row as two times at one width. | Darkness changes with normalisation, so compare only with a stated convention.

## 130. `time-scale-patterns-why` topic 3, why, 1 min (ends at 187.5)
**Why learn time-scale patterns? Three daily rhythms looked different.**
Text: A 2018 analysis compared two-week activity records from three people. / All had a strong ridge near 1,440 min, with different shorter-period patterns. / Read the time and period together to see how rhythms differ.
Labels: Schematic / Two weeks / Period, min / Near 1,440 min
Screen: One diagram with three narrow, aligned period-versus-time strips. A common horizontal guide at about 1,440 min locates the reported ridges, without exact ridge tracks, powers or timings. At the shorter-period end use neutral region brackets, not invented patches. Moves: a shared ruler advances across the strips, then two comparison brackets move together to a shorter-period region.
Steps: Hold the three aligned strip outlines blank and the shared time ruler at the left edge of a two-week label. > Sweep the common cursor across the strips over two seconds, keeping the ridges hidden until the period comparison begins. [Text 1] > Extend three horizontal guide segments near 1,440 min, one in each strip, and highlight the shorter-period regions where the paper describes differences. [Text 2] > Move the common time cursor across the marked regions while the period guide stays fixed; end with both time and period coordinates in view. [Text 3]
Data: E36
Why here: The shared daily band and differing shorter rhythms require interpretation of two dimensions rather than a single peak.
Talk: Records were continuous activity counts. | The paper relates about 1,440 min to a daily rhythm. | The guide shows the shared region; the study reports variation in intensity and instantaneous period.

## 131. `time-scale-patterns-analogy` topic 3, analogy, 1 min (ends at 188.5)
**A track that continues tells a different story.**
Text: One wheel stays in its lane. The other crosses briefly.
Labels: Long track / Short track / Schematic
Remember: In a time-scale map, a long mark and a short patch suggest different durations.
Screen: Two wheeled suitcases move along a dark mat from left to right in parallel lanes, one following a lane throughout and one crossing a pale lane only midway. Wheel marks are left only on the mat. Moves: fixed speed left to right with rolling contact.
Steps: Hold the first case at the left edge of the mat; the second waits off the pale lane before entering. > Roll the first case across the full length, leaving a continuous dark track behind its turning rear wheels. [Text 1] > Replay alongside it while the second case rolls onto the pale lane halfway across, then turns off it; keep both marks and hold the brief intersection. [Remember]
Data: illustration
Why here: Forward distance stands for elapsed time, lanes for scale, and the continuous mark for a ridge that persists.
Talk: Follow the wheel contact point and see how long each mark continues. | Movement across a lane represents a scale change later. | The drawn marks have sharp edges; transform patterns generally spread.

## 132. `time-scale-patterns-definition` topic 3, definition, 2 min (ends at 190.5)
**A ridge tracks strong responses across time.**
Text: A ridge held near scale 4 from 2 to 6 s lasts about 4 s. / A patch covers a brief time or a limited range of scales.
Labels: Time, s / Scale / Ridge / Patch / Schematic
Remember: A ridge tracks a repeated local response. A short patch suggests activity confined in time.
Screen: On x=0–8 s and a=1–6 draw one simplified strong band at scale 4 from 2–6 s and one patch around time 5 s near scale 1.5, with no quantitative intensity key. Moves: reading cursor builds the ridge then encloses the patch.
Steps: Start with the time cursor at 2 s and both features faintly outlined without filling. > Run the cursor to 6 s along the constant-scale ridge, filling behind it; move the endpoint difference 6−2 into the 4 s span bracket. [Text 1] > Scan a small connected patch near 5 s and let its bounding brace close over adjacent scales and times, keeping the ridge visible. [Text 2] [Remember]
Data: illustration
Why here: The geometry names two patterns and translates their horizontal extent into an interpretable number.
Talk: A ridge follows a local maximum across scale as time changes. | A flat ridge indicates a roughly stable characteristic scale. | The colour threshold or edge blur can move a duration estimate.

## 133. `time-scale-patterns-signal` topic 3, signal, 1.5 min (ends at 192)
**A short burst can share a map with a steady rhythm.**
Text: The 4 Hz ridge persists through the middle of the record. / A 12 Hz burst contributes a short patch near 3 s.
Labels: Time, s / Scale / 4 Hz guide / 12 Hz guide / Schematic
Remember: A long ridge can survive alongside a short burst at a different scale.
Screen: Sample x at 96 Hz over 0 ≤ t < 6 s: x=sin(2π·4t)+2g(t)sin(2π·12t), where g=sin²(π(t−2.5)) on 2.5–3.5 s, zero elsewhere. Display 1–5 s and scales 4–27 at 0.1 increments. Use ψ(u)=(exp(i6u)−exp(−18))exp(−u²/2), unitless scale in samples, sum x[n]ψ*((n−b)/a)/√a with |n−b|≤4a. Fixed 0–45 intensity key. Dashed equivalent-frequency guides a=6·96/(2πf). Moves: one common recording and map reveal cursor, with retrospective column reveal.
Steps: Begin with x-axis, curve and computed map hidden right of the 1 s cursor. No cells extend beyond the computed data. > Draw the trace and its completed map columns left to right to 2.5 s; follow the dark band near the 4 Hz guide. [Text 1] > Advance past the burst to 5 s as the short patch appears near the 12 Hz guide and fades. Hold the map with both guides visible. [Text 2] [Remember]
Data: synthetic: 4 Hz tone plus tapered 12 Hz burst; sampled Morlet CWT
Why here: The persistent oscillation and short added burst produce distinct structures whose positions can be checked against the synthesised trace.
Talk: The scale guides give approximate centre frequencies for this shape. | Show the known burst envelope on the trace in the debrief. | Wavelet spread makes the intensity patch wider than a precise timing marker.

## 134. `time-scale-patterns-edge-limits` topic 3, limits, 2 min (ends at 194)
**The record ends can distort the map.**
Text: At large scales, the copy can extend past the last sample. / Use the marked region as a caution when reading edge patterns.
Labels: Record end / Observed samples / Outside record / Schematic
Remember: Wider copies reach the record boundary earlier, so their edge responses need greater caution.
Screen: Use the prior 0–6 s synthetic record, showing only the last 2 s of its trace and two analysing footprints with radii 0.25 and 1.0 s. These footprints illustrate finite reach, not a computed cone boundary. Moves: a shared centre advances from 4.5 to 5.9 s, and diagonal hatching grows only where a footprint enters t ≥ 6 s.
Steps: With both footprints centred at 4.5 s, show exactly the same visible samples below them and an unfilled region beyond 6 s. > Move their centres to 5.5 s in one second. Hatch the wide footprint’s part beyond 6 s while leaving the narrow footprint unchanged. [Text 1] > Advance centres to 5.9 s and let both show missing support beyond 6 s; keep the observed samples frozen behind the edge line. [Text 2] [Remember]
Data: synthetic: finite six-second record and schematic footprints
Why here: Students see why the map near the ends needs more caution, especially at larger scales.
Talk: Real software may pad, reflect or mark an edge region. | Cone-of-influence conventions depend on the wavelet and display. | Inspect the trace and the padding rule before reading a late patch.

## 135. `outline-dwt-wavelet-processing` topic 4, outline, 1 min (ends at 195)
**The DWT and wavelet processing**
Text: The DWT splits a signal into approximation and detail coefficients, level by level. / Thresholding, feature extraction and compression all act on these coefficients.
Screen: Use the blue outline panel and six roadmap cards. Highlight topic 4 with a blue branch and orange side branches. Keep the earlier cards fully visible and set future cards to 40% opacity. Stack cards on phones.
Steps: On arrival show the topic cards and its two take-home lines.
Data: illustration
Why here: Link the transform to the operations performed on its output.
Talk: Recall the choice of short and long analysing shapes. | Point to the branching path on the incoming card. | Connect coefficient changes to the eventual time trace.

## 136. `split-levels-why` topic 4, why, 1 min (ends at 196)
**Why learn multilevel decomposition? Seven levels reached the fetal ECG band.**
Text: A 2019 study processed abdominal recordings with stationary wavelet methods. / Seven levels reached the range of interest, about 8–20 Hz. / The number of splits determines how far down in frequency the analysis reaches.
Labels: Schematic / Abdominal recording / Wavelet levels / Range of interest
Screen: Place an outlined abdominal-record icon left and seven numbered branch junctions descending at right. Use blue for the path that continues and orange for side branches. No waveform. Moves: a blue processing marker follows the descending path.
Steps: Start at the unfilled abdominal-record outline with the branch path empty. > Send the outline from the left to the first junction over 1 s. [Text 1] > Advance a blue marker down the seven junctions in 2 s and illuminate a bracket labelled 8–20 Hz at the end. [Text 2] > Sweep back along the same blue path in 1 s and hold at the last junction, with the bracket fixed. [Text 3]
Data: E37
Why here: The depth of the split explains why the study analysed progressively slower components.
Talk: Name the 2019 fetal ECG post-processing study. | The authors studied twenty recordings from ten pregnant women at 21–27 weeks of gestation. Seven was their selected analysis depth. | The next scene isolates the idea of splitting the remaining coarse branch.

## 137. `split-levels-analogy` topic 4, analogy, 1 min (ends at 197)
**Each sorting pass sends one tray on to the next.**
Text: Only the coarse tray goes on to the next sieve.
Labels: Schematic / Coarse tray / Side trays
Remember: One output from each split is saved while the other goes through the next split.
Screen: Use three stacked tilted sieves with 8 mm, 4 mm and 2 mm openings, with blue coarse trays and orange catch trays. Eight dry beads of mixed sizes start at the upper rim. Moves: beads roll with gravity, falling at openings.
Steps: Hold eight beads behind the closed upper gate, with each exit empty. > Open the gate and let beads either roll into an orange side tray or fall through to the blue tray over 2 s. Tip the blue tray onto the next sieve. [Text 1] > Tip the second blue tray onto the third sieve and hold with three orange catch trays separate. [Remember]
Data: illustration
Why here: Each blue tray is the branch processed next and each orange tray is a saved band.
Talk: Follow beads through one gate. | A physical sieve sorts by diameter. The signal split uses filters. | See what the two numerical outputs represent.

## 138. `dwt-definition` topic 4, definition, 1.5 min (ends at 198.5)
**The DWT records a pair as two numbers.**
Text: The discrete wavelet transform (DWT) gives wavelet measurements at chosen scales and positions. / a = (L+R)/2, d = (L−R)/2. / L=2, R=4 give a=3, d=−1.
Labels: Schematic / Left L / Right R / Mean a / Half-difference d
Remember: A pair mean and a signed half-difference preserve both input values in this Haar example.
Screen: Place two dark sample stems at 0 and 1 ms, with heights 2 and 4 units on a −2 to 4 unit axis. Blue a and orange d output slots sit below. Moves: a window slides right to enclose both stems.
Steps: Keep the pair window just left of the two stems and both output slots empty. > Slide the window over both stems in 1 s and separate one blue and one orange route from it. [Text 1] > Carry copies of the sample labels into the L and R slots in each equation over 1 s. [Text 2] > Send 3 into the blue slot and −1 into the orange slot, one above and one below their zero lines. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Show one invertible Haar pair using averages and half-differences for simple arithmetic.
Talk: Read L and R in time order. | The convention is a rescaled Haar transform. | A standard orthonormal Haar pair uses √2 in both denominators.

## 139. `split-levels-definition` topic 4, definition, 1.5 min (ends at 200)
**A new level splits the previous coarse output.**
Text: Multilevel decomposition repeats the split on the coarse output. / N → N/2 values in each branch per split. / 8 → 4 → 2 → 1 coarse values.
Labels: Schematic / Coarse branch / Saved changes / N input values
Remember: In this dyadic example, only the coarse sequence is split again.
Screen: Start with eight dark tiles representing values on a horizontal indexed row. Add three nested levels below with blue and orange lanes. Moves: paired tiles travel down from their row to the next branch joint.
Steps: Hold the eight tiles in the top row with three empty rows below. > Drop each adjacent pair into its first split, leaving four tiles in each lower lane in 1 s. [Text 1] > Move the four blue tiles into the second split and send two tiles into each output lane in 1 s. [Text 2] > Use the last two blue tiles to fill one blue and one orange slot on level three. Keep past orange rows fixed. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Separate the one-pair operation from applying it again to its own coarse output.
Talk: Count the inputs to one level. | Each branch has half as many values for this even-length example. | The saved side rows stay available for reconstruction.

## 140. `split-levels-signal` topic 4, signal, 2 min (ends at 202)
**Later splits use wider spans of the same record.**
Text: First split gives blue values [3, 7, 4, 4]. / The next blue rows are [5, 4] and [4.5].
Labels: Schematic / Input / Coarse values / Saved changes
Remember: The final blue value represents eight samples here, while first-level values represent pairs.
Screen: Sample axis 0–7 ms at 1 ms steps, vertical axis 0–8 units. Dark input [2,4,6,8,4,4,4,4]. Blue rounded tiles for coarse values, orange pointed tiles for signed differences. Moves: a black leading point traces the input left to right over 2 s.
Steps: Keep the moving point at 0 ms and the three output rows blank. > Trace all eight samples and lower adjacent pairs into the first split. Hold blue blocks at 3, 7, 4 and 4. [Text 1] > Bring the blue blocks together in pairs to form 5 and 4. Merge those to make 4.5, centred over the full span. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Connect the branch diagram to the support of each output along the time axis.
Talk: Point to the widening horizontal supports. | Saved orange changes still represent shorter features. | Read what the blue numbers mean next.

## 141. `approximation-why` topic 4, why, 1 min (ends at 203)
**Why learn approximation coefficients? An ECG study removed baseline drift.**
Text: A 2021 study added baseline drift to MIT-BIH ECG record 100m. / At eight levels with symlet 8, the method removed the low-band approximation coefficients. / The slow branch gives you a place to act on drift.
Labels: Schematic / ECG record / Added baseline / Slow branch
Screen: Place two outlined source tiles above a merge junction, then a blue slow branch below an eight-junction path. Show no ECG output or trace. Moves: tiles move down towards the split, with blue blocks exiting the slow branch.
Steps: Hold the two source tiles apart above the junction. > Slide the grey added-baseline tile down into the outlined ECG tile at the junction in 1 s. [Text 1] > Run a blue marker through the eight junctions and divert the final slow-band blocks to the removal slot over 2 s. [Text 2] > Move the last blue block out of the path and hold on the empty slot where it sat. [Text 3]
Data: E38
Why here: The study operated on coefficients in the band associated with drift.
Talk: Name the database record and experimental addition of baseline. | This scene ends at the coefficient operation. | Ask what a slow branch contains when there is no drift.

## 142. `approximation-analogy` topic 4, analogy, 1 min (ends at 204)
**A straight bar can balance two unequal weights.**
Text: The balance point gives one shared position.
Labels: Schematic / Blue fulcrum / Equal weights
Remember: The pair mean is the shared level for two equally weighted samples.
Screen: Equal masses sit on a horizontal bar at 2 cm and 4 cm. A blue fulcrum rolls on a track under the bar. Moves: in separate supported trials the fulcrum rolls from 2 to 3 cm and the released bar tips or balances.
Steps: Hold the bar on temporary stands with the fulcrum under the left mass. > Lower the stands slightly and let gravity tip the unsupported right end down. Restore the stands and roll the fulcrum right to 3 cm in 1 s. [Text 1] > Lower the stands again. The centred fulcrum now supports the level bar. Hold the shared midpoint. [Remember]
Data: illustration
Why here: The two equal weights map to two samples and the fulcrum location maps to their mean.
Talk: Follow the tilt after support is released. | The bar uses distances and equal masses. Signals use sample values. | Move that midpoint to a blue sample tile.

## 143. `approximation-definition` topic 4, definition, 1.5 min (ends at 205.5)
**An approximation coefficient keeps the local level.**
Text: Approximation coefficients describe the coarse part of a signal. / a = (L+R)/2. / L=2, R=4 give a=3.
Labels: Schematic / Samples L and R / Pair mean a
Remember: In this Haar convention the approximation coefficient is the local pair mean.
Screen: Draw two black stems at 0 and 1 ms, 2 and 4 units, on an amplitude axis from 0 to 4. The blue midpoint rides a vertical guide between them. Moves: the pair window encloses the stems and the guide rises.
Steps: Hold the window just before the pair, with the guide at zero. > Move the pair frame into place and send a blue tile towards the midpoint guide. [Text 1] > Carry 2 and 4 into the two numerator slots over 1 s, then move the summed tile into the divide-by-two step. [Text 2] > Land the result 3 on the guide and extend the blue level across the pair. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Give students the blue output in isolation before they interpret omitted variation.
Talk: Read the two stems and their shared level. | Other wavelets use weighted combinations over more samples. | Now watch the blue row span the record.

## 144. `approximation-signal` topic 4, signal, 2 min (ends at 207.5)
**Keeping only the blue branch smooths the sample pairs.**
Text: First level: [3, 3, 7, 7, 4, 4, 4, 4]. / Second level: [5, 5, 5, 5, 4, 4, 4, 4].
Labels: Schematic / Input / Coarse-only output
Remember: Setting the saved differences to zero removes within-block changes from the rebuilt trace.
Screen: Sample axis 0–7 ms at 1 ms steps, vertical axis 0–8 units. Dark input [2,4,6,8,4,4,4,4]. Blue rounded tiles for coarse values, orange pointed tiles for signed differences. Moves: a black leading point traces the input left to right over 2 s.
Steps: Start the black point at the initial stem, with the blue comparison plot empty. > Trace the input, then drop each pair to its blue mean and extend that value across its two sample positions. [Text 1] > Merge adjacent blue sections into spans of four samples. Stop at levels 5 and 4 on the same axes. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Distinguish stored blue coefficients from their coarse-only reconstruction on the original time grid.
Talk: The repeated values are reconstructed samples. | Observe the lost rise across the first four samples. | Which saved quantities would restore it?

## 145. `detail-why` topic 4, why, 1 min (ends at 208.5)
**Why learn detail coefficients? An ECG study edited the fast changes.**
Text: A 2025 experiment added muscle noise to the ECG from subject 101. / A mask selected detail coefficients for smoothing before reconstruction. / Detail coefficients give you a way to target local changes.
Labels: Schematic / Added muscle noise / Mask / Detail path
Screen: Show a record outline above a splitter, with a blue upper stream and orange lower stream and a grey mask seated over the lower lane. No amplitudes, gain or output waveform. Moves: the record passes the splitter and orange groups pass under the mask.
Steps: The outlined record waits at upper left and both lanes are empty. > Move the added-noise tile into the subject 101 record outline over 1 s. [Text 1] > Feed the outline into the splitter. Advance the orange packets under the grey mask in 2 s. [Text 2] > Move selected orange groups into a smoothing slot while the blue lane passes it. Hold before the inverse step. [Text 3]
Data: E39
Why here: The documented mask shows that a detail stream can be processed selectively.
Talk: Name the stationary wavelet transform used by the authors. | Muscle noise was added for the experiment. | Introduce the signed change measured by the orange stream in our example.

## 146. `detail-analogy` topic 4, analogy, 1 min (ends at 209.5)
**The tilt of a seesaw shows which side is lower.**
Text: Swapping the loads reverses the tilt.
Labels: Schematic / Left seat / Right seat / Hinge
Remember: A signed difference gives both the size and direction of a local change.
Screen: Draw a fixed blue hinge with equal orange-marked arms. One puck on the left and two on the right start on a supported level beam. Moves: the beam turns about the fixed hinge as loads act.
Steps: Hold the arm level on a stand with the unequal pucks seated. > Lower the stand and let the right seat fall. Reset the supported arm, then slide one puck from right to left and release again. [Text 1] > Let the left seat fall to the same stop angle on the opposite side and hold there. [Remember]
Data: illustration
Why here: The two seat loads map to sample values. The opposing torque signs map to signed differences.
Talk: Watch which end falls as the larger load changes sides. | The angle need not be proportional to load difference. | In the sample calculation, use left minus right.

## 147. `detail-definition` topic 4, definition, 1.5 min (ends at 211)
**A detail coefficient records signed change.**
Text: Detail coefficients measure local change at a chosen scale. / d = (L−R)/2. / L=2, R=4 give d=−1.
Labels: Schematic / Samples L and R / Half-difference d
Remember: With left minus right, a rising pair has a negative detail coefficient.
Screen: Put dark samples at 0 and 1 ms, heights 2 and 4. Place an orange signed rail −2 to 2 units under them. Moves: a bracket spans first the two samples, then the subtraction path.
Steps: Hold the bracket above the left sample and the signed rail empty. > Extend the bracket from the left sample to the right sample in 1 s and track their height difference. [Text 1] > Move 2 to the left slot and 4 to the right slot in the subtraction, then send −2 through the halving step. [Text 2] > Move the orange pointer down the signed rail from 0 to −1 in 1 s and hold. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Link the sign of the detail to sample order.
Talk: A flat pair gives zero in this Haar convention. | A large detail can be signal or noise. | See how changes line up with the original sample pairs.

## 148. `detail-signal` topic 4, signal, 2 min (ends at 213)
**Flat pairs leave zeros in the orange row.**
Text: Rising pairs give −1 and −1. / Flat pairs give 0 and 0.
Labels: Schematic / Input / Signed detail
Remember: The orange row answers where and in which direction pairs change.
Screen: Sample axis 0–7 ms at 1 ms steps, vertical axis 0–8 units. Dark input [2,4,6,8,4,4,4,4]. Blue rounded tiles for coarse values, orange pointed tiles for signed differences. Moves: a black leading point traces the input left to right over 2 s. Add a lower detail rail at pair centres, −2 to 2 units.
Steps: Start with the input point at 0 ms and the orange row empty. > Advance through the first four samples, drawing their two rises. Extend signed orange stems down to −1 at both pair centres. [Text 1] > Continue over the two flat pairs. Land orange zero marks at 4.5 and 6.5 ms, aligned with their pairs. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Compare falling orange stems against flat orange markers at the matching time positions.
Talk: Read the original rise together with the negative sign. | A zero in this row means the two samples match. | Recover the whole record by bringing both rows back together.

## 149. `reconstruction-why` topic 4, why, 1 min (ends at 214)
**Why learn reconstruction? An ECG study rebuilt two versions for comparison.**
Text: A 2022 study used MIT-BIH ECG record 117 and a version with added noise. / The procedure used nine levels and the db8 wavelet. / The inverse transform returns both versions to the time domain for comparison.
Labels: Schematic / Original input / Noisy input / Inverse transform
Screen: Place blue and grey input outlines at left, separate coefficient lanes across the middle and two outlined time-record destinations at right. No traces or scores. Moves: the record outlines travel through parallel lanes left to right.
Steps: Hold the two outlined inputs at the left. > Move each record into its own lane in 1 s. [Text 1] > Run branch markers through nine marked junctions in both lanes over 2 s. [Text 2] > Bring the resulting tiles together in each inverse block and emit two outlines at right in 1 s. [Text 3]
Data: E40
Why here: The experiment compares results in time after reassembling the levels.
Talk: Identify record 117 and the experimental noisy version. | The drawing describes a procedure, with no error values plotted. | Now rebuild a pair by hand.

## 150. `reconstruction-analogy` topic 4, analogy, 1 min (ends at 215)
**A frame can be reset from its centre and its offsets.**
Text: The paired stops move equally in opposite directions.
Labels: Schematic / Centre carriage / Linked stops
Remember: An inverse split restores the two values from their shared centre and signed offset.
Screen: Show two orange stops fitted to a blue sliding carriage on a ruler. A centred screw pushes the stops apart by equal distances. Moves: the carriage rolls right and the stops slide along their guides.
Steps: Hold the joined stops over the left end of the track. > Roll the blue carriage to the middle and turn the screw to slide one orange stop each way over 2 s. [Text 1] > Run both stops firmly against their collars and hold with the carriage centred between them. [Remember]
Data: illustration
Why here: The carriage maps to the mean and the equal opposite movements map to addition and subtraction of the half-difference.
Talk: Watch both stops stay equally far from the carriage. | The hardware does not perform the wavelet calculation. | Use the sign to assign the recovered left and right values.

## 151. `reconstruction-definition` topic 4, definition, 1.5 min (ends at 216.5)
**The inverse split recovers both samples.**
Text: Decomposition splits samples. Reconstruction reverses the split. / L=a+d, R=a−d. / a=3, d=−1 give L=2, R=4.
Labels: Schematic / Mean a / Half-difference d / Left L / Right R
Remember: With all Haar outputs kept, combining them in reverse order recovers the original samples.
Screen: Place blue 3 and orange −1 tiles above the inverse junction. The empty stems at 0 and 1 ms share a 0–4 unit axis. Moves: tiles route into two formula lines and outputs land at the stem positions.
Steps: Keep both source tiles above the junction and the output stems at zero. > Slide the blue and orange tiles down to the junction in 1 s and fork copies to two paths. [Text 1] > Carry blue 3 into both equations and orange −1 into the plus and minus positions in 1 s. [Text 2] > Lower result 2 onto the left stem and raise the right stem to 4. Hold both. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Explain how two saved numbers determine two original values.
Talk: Use the signed value −1 on both paths. | Right subtraction of −1 is addition of 1. | Undo each split from the deepest one back.

## 152. `reconstruction-signal` topic 4, signal, 2 min (ends at 218.5)
**Reconstruction visits the levels in reverse order.**
Text: The tree restores [5, 4], then [3, 7, 4, 4]. / The original eight samples return in order.
Labels: Schematic / Original / Rebuilt
Remember: For an unchanged set of coefficients, the rebuilt and input values line up sample for sample.
Screen: Sample axis 0–7 ms at 1 ms steps, vertical axis 0–8 units. Dark input [2,4,6,8,4,4,4,4]. Blue rounded tiles for coarse values, orange pointed tiles for signed differences. Moves: a black leading point traces the input left to right over 2 s. Use aligned 0–8 unit axes above and below. The lower trace starts empty.
Steps: Draw the original in grey over 2 s and hold it. Park blue 4.5 and orange 0.5 above the lower axis. > Carry the deepest pair through the inverse junction. Pair 5 and 4 with −2 and 0 to recover [3,7,4,4]. [Text 1] > Combine that row with [−1,−1,0,0]. As each pair lands, advance the lower point from 0 to 7 ms. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Make level order and coefficient ownership visible before showing edited reconstruction.
Talk: Point to the matching time indices and identical vertical scales. | The side row used must belong to the same split. | Keep this unedited baseline for the processing slides.

## 153. `resolution-view-why` topic 4, why, 1 min (ends at 219.5)
**Why learn multiresolution signal representation? Rotor vibration spans bands.**
Text: A 2009 lab study compared measured vibration from healthy and cracked rotors. / One detail band covered about 19.53–39.06 Hz. / Separate bands let you compare vibration over several frequency ranges.
Labels: Schematic / Healthy rotor / Cracked rotor / Frequency band
Screen: Draw two labelled rotor cross-sections with an outline notch fixed to one rotor, and a schematic frequency rail below. D8 has an endpoint bracket. Moves: rotors turn about their shafts at arbitrary display speed. No amplitudes or crack growth.
Steps: Start with the two rotor schematics paused and the frequency rail empty. > Turn both rotors one schematic revolution in 2 s. [Text 1] > Slide a blue marker along the rail into the D8 bracket, then mark both source endpoints in 1 s. [Text 2] > Sweep the marker to neighbouring band outlines and hold all the bands on the same rail. [Text 3]
Data: E41
Why here: The lab case makes band-by-band comparison a separate task from obtaining the decomposition.
Talk: Use the authors’ approximate D8 band. | The rotor is a moving schematic, with no amplitude comparison shown. | Ask how time resolution changes from a high band to a low band.

## 154. `resolution-view-analogy` topic 4, analogy, 1 min (ends at 220.5)
**The same street looks different through two zoom settings.**
Text: The wide view keeps the route while the close view shows a short bump.
Labels: Schematic / Wide view / Close view
Remember: One scale can show a brief change while a coarser view shows the surrounding pattern.
Screen: Draw one blue delivery route with a shallow bend and one orange speed cushion. A bicycle rolls smoothly left to right. Two aligned view frames track it with different physical spans. Moves: the wheels turn and rise only when they meet the cushion.
Steps: Hold the bicycle to the left of the cushion and show both view frames. > Roll the bike forward over 2 s. The front wheel rises on contact while the wide frame also retains the surrounding bend. [Text 1] > Let the rear wheel cross the cushion, then hold both screens at the same route location. [Remember]
Data: illustration
Why here: The route maps to the full record, the bump to a local change and view span to scale.
Talk: Follow the same bike in both views. | A zoom changes framing, while a wavelet also filters the signal. | Look at which time positions the bands describe.

## 155. `resolution-view-definition` topic 4, definition, 1.5 min (ends at 222)
**Each scale describes a different span of the same record.**
Text: A multiresolution signal representation keeps one record at several scales. / At level j, each Haar value spans 2ʲ samples. / At j=2, the span is 4 samples.
Labels: Schematic / Level j / Time span
Remember: Align the bands in time before comparing where a change occurs.
Screen: Put eight black time ticks at 0–7 ms. Align orange brackets for pairs, then blue-outlined brackets for groups of four, below the same ticks. Moves: a cursor advances 1 ms at a time across eight positions in 2 s.
Steps: Hold the cursor at the first tick with the bands blank. > Advance across all eight positions while alternate bracket widths grow on the aligned rows. [Text 1] > Carry j from each row title into the exponent as that row’s first bracket closes. [Text 2] > Join two adjacent two-sample outlines into one four-sample bracket and land 4 beside it. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Build on the earlier multiresolution-analysis definition and express the representation as aligned scale rows.
Talk: The example uses dyadic Haar supports. | These spans do not describe every wavelet filter. | Now inspect a fast local change over a slower shift.

## 156. `resolution-view-signal` topic 4, signal, 2 min (ends at 224)
**Neighbouring scale rows can highlight different changes.**
Text: The first detail row finds two rising pairs. / The second detail row finds a rise between adjacent pair means.
Labels: Schematic / Input / Level 1 detail / Level 2 detail
Remember: A change can occupy several scales, so read both its coefficient and its time span.
Screen: Sample axis 0–7 ms at 1 ms steps, vertical axis 0–8 units. Dark input [2,4,6,8,4,4,4,4]. Blue rounded tiles for coarse values, orange pointed tiles for signed differences. Moves: a black leading point traces the input left to right over 2 s. Two signed rails each span −2 to 2 units, aligned to input time.
Steps: Hold the trace at 0 ms. Beneath it leave both orange rows empty. > Trace all eight points and lower the first-level stems [−1,−1,0,0] under their two-sample supports. [Text 1] > Link the first two blue averages, 3 and 7, and drop their half-difference to −2 under the four-sample support. Land the other at 0. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Make each visible difference attributable to the input or to pair means already computed.
Talk: Compare the same first four sample positions across both rows. | Each coefficient has a support interval in this example. | Now consider letting signal content choose the band edges.

## 157. `adaptive-bands-why` topic 4, why, 1 min (ends at 225)
**Why learn the Empirical Wavelet Transform? A bearing fault band was missed.**
Text: A 2024 comparison used compound-fault vibration from the Paderborn bearing dataset. / In Figures 18 and 19, the inner-race fault was not visible with this method. / Bands chosen from a spectrum can still miss a weak component.
Labels: Schematic / Bearing record / Outer race / Inner race
Screen: Show a bearing cross-section with a blue inner race on the shaft, orange outer race on a stationary housing and dark rolling elements between. Put two outlined result slots below. Moves: the shaft and inner race turn slowly and the rolling elements orbit. The view is schematic and has no numeric axis.
Steps: Hold the bearing cross-section paused, with both result slots unfilled. > Start the inner race rotating in the fixed housing. The rolling elements orbit as the record tile travels from the bearing to the analysis frame in 2 s. [Text 1] > Sweep the result cursor from the outer-race slot with a marked band to the empty inner-race slot in 2 s. [Text 2] > Trace the inner-race circle once while the shaft turns, then pause with its result slot empty. [Text 3]
Data: E4
Why here: The comparison documents a miss with data-derived bands in one example.
Talk: Locate the Paderborn compound-fault comparison. | Figures 18 and 19 and their discussion concern the reported configuration. | The teaching example next isolates how a band boundary may move.

## 158. `adaptive-bands-analogy` topic 4, analogy, 1 min (ends at 226)
**A divider can move when two groups move apart.**
Text: The divider follows the gap between the groups.
Labels: Schematic / Blue group / Orange group / Sliding divider
Remember: Boundaries chosen from the data can move when prominent groups move.
Screen: Two groups of marbles are held in shallow cups on a table, with cup centres at 2 and 6 grid marks. The divider rides a separate straight track between them. Moves: a hand slides the right cup along the table and then shifts the divider.
Steps: Hold the cups at 2 and 6 and the divider at 4. > Slide the orange cup right to grid mark 8, then slide the divider right from 4 to 5 in 1 s. [Text 1] > Hold both cups steady and roll one spare marble along the gap until it gently stops against the divider. [Remember]
Data: illustration
Why here: Cup centres map to prominent spectral peaks and the moving divider maps to an adaptive band edge.
Talk: The divider follows the positions of the cups. | Real spectra can have weak or overlapping peaks. | One simple boundary rule uses the midpoint.

## 159. `adaptive-bands-definition` topic 4, definition, 1.5 min (ends at 227.5)
**The Empirical Wavelet Transform adapts its bands.**
Text: The Empirical Wavelet Transform builds bands from the signal spectrum. / Example boundary b=(p+q)/2. / Peaks p=2 Hz and q=6 Hz give b=4 Hz.
Labels: Schematic / Frequency peaks p, q / Band edge b
Remember: Estimate spectral boundaries first, then build filters for the resulting bands.
Screen: Draw a frequency axis 0–8 Hz with schematic peaks at 2 and 6 Hz, a blue band left and orange band right. Moves: a scan cursor travels from 0 to 8 Hz and a divider slides from the lower edge of the panel to the midpoint.
Steps: Hold the scan cursor at 0 Hz and the divider below the chart. > Trace the two peaks as the cursor crosses the axis in 2 s. Shade each side lightly after the cursor passes. [Text 1] > Lift the two observed frequency labels into the two numerator positions and halve their sum. [Text 2] > Move the resulting 4 marker onto the axis midpoint and open both shaded bands from that divider. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Show one admissible midpoint rule as an example of adaptive partitioning, followed by filter construction.
Talk: The peak locations are illustrative. | Practical implementations may use different boundary rules. | Compare two signals holding the rule fixed.

## 160. `adaptive-bands-signal` topic 4, signal, 2 min (ends at 229.5)
**A moved spectral peak shifts the band edge.**
Text: A 2 Hz and 6 Hz pair gives a 4 Hz boundary. / Replace 6 Hz with 8 Hz and the boundary moves to 5 Hz.
Labels: Schematic / Time signal / Spectrum / Band edge
Remember: The bands can move even when the signal is analysed with the same boundary rule.
Screen: Use x(t)=sin(2π·2t)+0.6 sin(2π·ft), f=6 or 8 Hz. The time axis is 0–1 s, amplitude −1.6 to 1.6. Below, plot Fourier line amplitudes on 0–10 Hz and 0–1 units. Moves: a leading point draws each 1 s trace in 2 s.
Steps: Start the first replay at 0 s, with both spectral lines hidden. > Draw the f=6 trace. As the sweep ends, raise the 2 and 6 Hz stems to 1 and 0.6, then move the divider to 4 Hz. [Text 1] > Replay with f=8. Raise the new stems and slide the divider from 4 to 5 Hz before widening the blue band. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Connect an actual change in the input sinusoid to a changed partition.
Talk: One-second replay gives integer-frequency bins here. | The upper tone moves while the lower one stays. | Ask what happens if one tone is too weak to supply a peak.

## 161. `adaptive-bands-method` topic 4, method, 1.5 min (ends at 231)
**Each adaptive band can supply its own time signal.**
Text: Split the 2 Hz and 6 Hz lines at the 4 Hz boundary. / Rebuild each band separately to see its contribution.
Labels: Schematic / Spectrum / Blue band / Orange band
Remember: An isolated spectral band can be turned back into a contribution on the original time axis.
Screen: Reuse the 1 s trace with unit 2 Hz and 0.6-unit 6 Hz sine waves. Show a positive frequency axis 0–8 Hz, amplitude 0–1 units, and two 0–1 s output axes, each −1 to 1 unit. Use ideal disjoint bands for this demonstration. Moves: the divider rises, then a leading point draws the two outputs in sequence.
Steps: Hold the two spectral stems at 2 and 6 Hz with both time axes unfilled. > Raise the divider at 4 Hz and expand the blue shading to its left and orange shading to its right, with one stem in each band. [Text 1] > Route each stem and its matching negative-frequency counterpart to its output. Draw two blue cycles and six orange cycles over the same 1 s. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Complete the move from partitioning a spectrum to reconstructing its bands.
Talk: The two outputs add to the input in this ideal example. | Practical EWT uses smooth filters near band boundaries. | Check how reliable the chosen boundaries are.

## 162. `adaptive-bands-limits` topic 4, limits, 1.5 min (ends at 232.5)
**Peak selection can miss a weak tone.**
Text: A 0.6 peak passes an illustrative acceptance line of 0.2. / At height 0.1, the same 6 Hz peak supplies no boundary.
Labels: Schematic / Frequency / Peak acceptance line / Weak peak
Remember: Missing a weak peak can leave its frequency inside a larger band.
Screen: Show matched spectral axes from 0–8 Hz and 0–1 amplitude, with a unit stem at 2 Hz in both. At 6 Hz the first stem rises to 0.6 and the second to 0.1. The blue acceptance line lies at 0.2 in both. Moves: scan each spectrum left to right in 2 s.
Steps: Hold both scans at 0 Hz. Keep both blue acceptance lines at 0.2 and both spectra blank. > Scan the first spectrum from 0 to 8 Hz and raise the stems at 2 and 6 Hz to 1 and 0.6. Accept both and land their central divider at 4 Hz. [Text 1] > Scan the second spectrum and raise its stems to 1 and 0.1. Hold it beside the first with the 6 Hz stem below the blue line and no interpeak divider. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Use a transparent toy peak-selection rule to explain a plausible limit without assigning a cause to the cited case.
Talk: The acceptance level is a teaching choice. | The real bearing case does not establish this cause. | Check robustness by changing how peaks are found.

## 163. `wavelet-features-why` topic 4, why, 1 min (ends at 233.5)
**Why learn wavelet feature extraction? Motor current became summary data.**
Text: A 2020 motor-bearing study summarised 2,720 one-second current signals. / The researchers used 11 decomposition levels. / A few numbers from each band let a classifier compare whole records.
Labels: Schematic / Current records / Wavelet levels / Feature row
Screen: Set an outlined stack of current records at left, 11 level notches in the middle and one table row frame at right. Moves: one record outline travels through the notches and contributes symbol tiles to the row.
Steps: Hold the record stack at left and the row empty at right. > Pull one outlined record right from the stack in 1 s. [Text 1] > Sweep an orange processing marker past the 11 level notches in 2 s. [Text 2] > Move summary tiles from the band lane into adjacent cells in the same row and hold. [Text 3]
Data: E42
Why here: The study turns each record into summaries suitable for comparing bearing conditions.
Talk: Name healthy, inner-race-fault and outer-race-fault cases. | The counts describe the laboratory dataset. | Show how one number can summarise all values in one band.

## 164. `wavelet-features-analogy` topic 4, analogy, 1 min (ends at 234.5)
**A tally can replace a long list of deliveries.**
Text: The total summarises the deliveries in one number.
Labels: Schematic / Parcel lane / Tally tray
Remember: A feature summarises one property of a record or band in a number.
Screen: Place four parcels on an orange belt at equal spacing, with a blue tally tray beside the pickup station. Moves: the belt carries parcels left to right and one tally bead falls for each parcel that meets the station.
Steps: Start the belt with the leading parcel just left of the pickup station. > Move all four parcels through the station over 2 s and release one tally bead per contact. [Text 1] > Tip the four beads into one tally slot and leave the parcel lane empty. [Remember]
Data: illustration
Why here: Parcels map to the values in one band and the tally maps to a summary of the group.
Talk: Watch one bead fall at each contact. | The next summary uses magnitudes and counts every coefficient. | Many different records can share one tally.

## 165. `wavelet-features-definition` topic 4, definition, 1.5 min (ends at 236)
**One feature can summarise a whole detail band.**
Text: Wavelet feature extraction summarises wavelet measurements as numbers. / E = Σd², with d a detail value. / d=[−1,−1,0,0] gives E=2.
Labels: Schematic / Detail values d / Sum E
Remember: Squaring removes the sign, so this feature measures strength and loses direction.
Screen: Use four orange stems at positions 1–4 and signed heights −1, −1, 0, 0. Blue unit area squares appear in an accumulator. Moves: a cursor scans the four stems left to right over 2 s.
Steps: Hold the cursor just before the first stem with the accumulator empty. > Advance the cursor along all four stems. At each one, copy its magnitude to a square side. [Text 1] > Move the two unit squares and two zero-area outlines into the sum in sequence. [Text 2] > Join the unit squares edge to edge and move the total 2 into the output cell. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Replace many signed numbers with one interpretable sum while preserving the connection to its inputs.
Talk: Call E the sum of squared coefficient values. | This rescaled Haar teaching convention does not conserve signal energy numerically. | To compare records, keep band, window and normalisation consistent.

## 166. `wavelet-features-signal` topic 4, signal, 2 min (ends at 238)
**More within-pair change raises the band summary.**
Text: [4,4,4,4] gives details [0,0] and E=0. / [3,5,3,5] gives details [−1,−1] and E=2.
Labels: Schematic / Samples / Detail values / Sum E
Remember: Two windows can share a mean while their detail summaries distinguish how much they change.
Screen: Compare two sequential replays on 0–3 ms and 0–6 units. The orange detail lane spans −2 to 2 units. Move the sample point at one position per half-second and pin each pair result at its centre.
Steps: Begin replay A at 0 ms with a blue mean guide fixed at 4. > Trace the four values at 4. Deposit two zero marks in the detail lane and send two zero squares to the sum cell. [Text 1] > Replay B on the same grid. Lower two stems to −1 and move their unit squares into adjacent slots, ending with total 2. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Show why a detail feature can distinguish records with identical average levels.
Talk: Point to the same blue level at 4. | The feature alone does not indicate the direction of a change. | Use a named target before treating those changes as unwanted.

## 167. `wavelet-denoising-why` topic 4, why, 1 min (ends at 239)
**Why learn wavelet denoising? An ECG study tested power-line removal.**
Text: A 2024 MIT-BIH database experiment added 50 Hz interference with harmonics to ECG segments. / Signed correlation improved by 10–72% over adaptive notch filtering. / Editing wavelet bands offers another way to target interference.
Labels: Schematic / Added interference / Reported improvement
Screen: Place ECG and interference input tiles at left, two processing-path outlines in the centre and a 0–100% improvement rail below. Moves: copies of the combined input travel through the two paths. No fabricated ECG trace.
Steps: Start with distinct record and interference outlines. > Slide the interference outline onto the record outline in 1 s. [Text 1] > Send copies down the two paths and sweep the rail from 10% to 72% in 2 s, leaving the interval marked. [Text 2] > Move the wavelet-path marker through its edit slot before the exit and hold the interval. [Text 3]
Data: E43
Why here: The comparison gives a measured reason to explore editing in the wavelet domain.
Talk: The metric is signed correlation, with the reported gain relative to the notch baseline. | The study added interference to fifty ten-minute segments from the MIT-BIH Normal Sinus Rhythm database. | Now isolate coefficient editing on a known teaching signal.

## 168. `wavelet-denoising-analogy` topic 4, analogy, 1 min (ends at 240)
**A guide stops a small wheel from rattling sideways.**
Text: The wheel follows the rail after the loose motion is restrained.
Labels: Schematic / Blue rail / Orange rattle
Remember: Wavelet editing can reduce a fast unwanted variation while leaving a slower change visible.
Screen: A wheeled cart rolls along a blue rail with a gentle bend. Its loose wheel rattles sideways between two flanges. Moves: the cart follows the bend as the wheel oscillates, then a guide shoe closes to limit the sideways travel.
Steps: Hold the cart left of the bend with the guide shoe open. > Roll the cart for 2 s. Let the orange wheel oscillate between the flanges, then lower the guide shoe and reduce the clearance. [Text 1] > Keep rolling as the cart reaches the end of the bend with the wheel centred in the guide. [Remember]
Data: illustration
Why here: Blue rail maps to the desired variation, wheel rattle to unwanted variation and guide to editing.
Talk: Follow the bend as the wheel motion changes. | Real interference and important features can share a band. | The next example chooses a whole band only because its contents are known.

## 169. `wavelet-denoising-definition` topic 4, definition, 1.5 min (ends at 241.5)
**Wavelet denoising edits and then rebuilds the signal.**
Text: Wavelet denoising reduces unwanted variation by editing coefficients before reconstruction. / Set edited d to 0. Rebuild with a±d. / [4,6] gives a=5, d=−1. Rebuild [5,5].
Labels: Schematic / Mean a / Detail d
Remember: Here removing a known unwanted difference leaves the shared level.
Screen: Draw two black stems 4 and 6 on a 0–6 unit axis at 0 and 1 ms. Blue tile 5 and orange tile −1 follow separate lanes through an edit junction. Moves: the scan point travels left to right over the pair.
Steps: Hold the point just before the first sample and the edit slot open. > Advance through the pair and route the mean to the blue path and the signed difference to the orange edit slot. [Text 1] > Move the orange stem from −1 to 0 and slide the blue and orange numbers into the inverse branches. [Text 2] > Lower 5 onto both rebuilt positions on the same axis, ending with a level pair. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Teach the transform, edit and inverse sequence with a pair that separates fast variation cleanly.
Talk: The pair is a teaching example with known unwanted variation. | The ± gives a+d on the left and a−d on the right. | Follow the same rule across a longer record.

## 170. `wavelet-denoising-signal` topic 4, signal, 2 min (ends at 243.5)
**The finest band carries the added ripple in this example.**
Text: The four pair details all equal −1. / Setting them to zero keeps the coarse values [5,5,7,7].
Labels: Schematic / Input / Finest detail / Coarse values
Remember: With exactly alternating interference, the adjacent pair means cancel that interference here.
Screen: Aligned sample axes run 0–7 ms, amplitude 0–9 units. Input is [4,6,4,6,6,8,6,8]. Blue clean reference is [5,5,5,5,7,7,7,7] and orange interference repeats [−1,1]. Moves: a leading point draws the current trace left to right over 2 s. Use a detail lane from −2 to 2 units at pair centres.
Steps: Park the moving point at 0 ms and leave the coefficient lanes empty. > Trace the eight noisy values. Fill the signed orange lane at −1 as each pair completes. [Text 1] > Move the four orange tips up to zero while the four blue coarse tiles stay anchored to their pair centres. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Show why this band edit works under a known construction, with the reconstruction shown next.
Talk: State the artificial ripple sequence. | Each pair contains one positive and one negative interference sample. | The blue values already carry the sustained step.

## 171. `wavelet-denoising-before-after` topic 4, before_after, 1.5 min (ends at 245)
**The rebuilt record keeps the sustained step here.**
Text: Before editing, each pair differs by 2 units. / After rebuilding, the ripple is gone and the 2-unit step remains.
Labels: Schematic / Before / After / Clean reference
Remember: Removing one band can work when the unwanted pattern and desired signal occupy different scales.
Screen: Aligned sample axes run 0–7 ms, amplitude 0–9 units. Input is [4,6,4,6,6,8,6,8]. Blue clean reference is [5,5,5,5,7,7,7,7] and orange interference repeats [−1,1]. Moves: a leading point draws the current trace left to right over 2 s. Use one shared axis with the before record grey, rebuilt points blue and reference a dashed line.
Steps: Draw the grey input with the leading point and park it at 7 ms. [Text 1] > Replay from 0 ms as edited pairs emerge at the blue reference levels, with a step between 3 and 4 ms. [Text 2] > Carry the two blue plateau labels into a difference bracket marked 2 units and hold both traces. [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Make the outcome visible with the original values and known clean reference on matching coordinates.
Talk: Compare both traces at the same positions. | The grey ripple is intentionally stronger than the blue line thickness. | A brief desired event in that band would also be affected.

## 172. `coefficient-cutoff-why` topic 4, why, 1 min (ends at 246)
**Why learn coefficient thresholding? Tunnel strain records were denoised.**
Text: A 2022 Hong Kong–Zhuhai–Macao Bridge study used immersed-tunnel strain data. / The zeroing rule sends coefficients below the chosen magnitude to 0. / The cutoff controls which small coefficients survive.
Labels: Schematic / Tunnel strain / Magnitude cutoff / Zero
Screen: Place an outline of an immersed tunnel and a strain sensor at left and a signed coefficient lane at right. Show no record values or gains. Moves: unscaled coefficient tokens travel from the tunnel sensor icon through a size gate.
Steps: Hold a tunnel cross-section and an idle collection point. > Send a record tile from the collection point to the coefficient lane in 1 s. [Text 1] > Pass one short token through the magnitude gate and move its tip to the zero line in 1 s, with no amplitude ticks. [Text 2] > Send a visibly longer token past the gate to remain in the output path. [Text 3]
Data: E60
Why here: The paper applies a size-based rule to structural monitoring data.
Talk: Name the immersed tunnel and the measured quantity, strain. | The token motion depicts the zeroing branch of the rule. | Do not infer perfect separation between signal and noise.

## 173. `coefficient-cutoff-analogy` topic 4, analogy, 1 min (ends at 247)
**Small parcels fall through the sizing grill.**
Text: The opening sets the smallest parcel that stays on top.
Labels: Schematic / Size opening / Retained parcel
Remember: The cutoff compares size regardless of the coefficient sign.
Screen: Place a 2 cm opening on a tilted orange grill in a side view. One 1 cm bead and one 3 cm ball roll towards the opening. Moves: they keep rolling until gravity drops the small bead or the larger ball bridges the gap.
Steps: Hold both balls uphill from the grill with the smaller one in front. > Release the gate. Roll the small bead into the opening and let it fall into the tray in 1 s. [Text 1] > Roll the larger ball across the opening on its rim. Hold it at the output. [Remember]
Data: illustration
Why here: Ball diameter maps to magnitude, the opening maps to the cutoff and collected beads map to zeroed values.
Talk: The opening stays fixed. | Coefficient magnitudes can be small even when their contents matter. | Apply the size rule to signed values.

## 174. `coefficient-cutoff-definition` topic 4, definition, 1.5 min (ends at 248.5)
**Hard thresholding keeps coefficients at or above the cutoff.**
Text: Coefficient thresholding edits a coefficient according to its magnitude. / Hard rule: set c=0 if |c|<T. / T=2: −1 becomes 0, −3 stays −3.
Labels: Schematic / Coefficient c / Threshold T
Remember: Hard thresholding retains the original sign and size of surviving values.
Screen: Draw an orange signed axis from −4 to 4 with stems −1 and −3 in separate lanes. Blue cutoff guides stand at −2 and 2. Moves: a measuring arm sweeps from zero to each stem and then compares its length with 2.
Steps: Hold the measuring arm folded at zero and both stems unedited. > Extend the arm from 0 to −1 and then −3, showing two lengths without changing the sign of either stem. [Text 1] > Slide the blue guides from zero out to ±2 and place the measured lengths into the comparison. [Text 2] > Move the −1 tip to zero. Let the −3 tip stay on its tick after its measuring arm passes the cutoff. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Show the absolute magnitude comparison and the operation on the original signed coefficient.
Talk: Explain that |c| is distance from zero. | The rule here keeps equality. | Soft thresholding also shrinks survivors, a different edit.

## 175. `coefficient-cutoff-signal` topic 4, signal, 2 min (ends at 250.5)
**Values at the cutoff survive this hard rule.**
Text: A cutoff of 2 turns [−3,−1,0,2] into [−3,0,0,2]. / The negative and positive sides use the same magnitude rule.
Labels: Schematic / Detail input / Edited detail / Cutoff guides
Remember: Loss of a small coefficient follows a numerical rule and says nothing by itself about physical importance.
Screen: The eight input samples [1,7,3,5,4,4,6,2] have pair means 4 and details [−3,−1,0,2]. Show a sample axis 0–7 ms, 0–8 units, with aligned signed rows −4 to 4. Moves: a leading point draws the input at 4 samples/s.
Steps: Start the scan point at 0 ms and park the blue guide pair at zero in the lower rows. > Trace the input and populate the detail row at pair centres. Then slide the blue guides out to ±2 and copy the edited values to the second row. [Text 1] > Pass the magnitude arm under the positive edge value and the negative survivor. Hold −3 and 2 fixed. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Make the equality boundary visible and apply it to actual coefficients of the teaching samples.
Talk: Point to the 2 exactly on the blue guide. | The sign is preserved for both retained values. | Look at the time samples affected by removing −1.

## 176. `coefficient-cutoff-before-after` topic 4, before_after, 1.5 min (ends at 252)
**An edited coefficient changes its reconstructed pair.**
Text: Before: the second pair is [3,5]. / After: it is [4,4], and the other pairs stay the same.
Labels: Schematic / Input / Rebuilt / Edited pair
Remember: Compare edited and original traces to see which local variation a cutoff removes.
Screen: Use two aligned 0–7 ms, 0–8 unit axes. Input [1,7,3,5,4,4,6,2] and output [1,7,4,4,4,4,6,2]. Orange braces track the pair at 2 and 3 ms. Moves: a black leading point traces the upper record in 2 s and a blue point draws the lower one after the edit.
Steps: Start the upper point at 0 ms and leave the lower plot blank. > Draw the upper trace and extend the orange brace only as the point passes 2 and 3 ms. [Text 1] > Rebuild pairs in order. At the brace, use mean 4 and edited difference 0 to land twice at 4. Trace the remaining pairs at their original values. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Connect a change in the coefficient row to its physical location on the time axis.
Talk: The brace covers the same two positions on both plots. | The deleted difference is the only edit here. | Now ask whether retaining fewer values can save storage.

## 177. `wavelet-compression-why` topic 4, why, 1 min (ends at 253)
**Why learn signal compression? An ECG study measured storage and quality.**
Text: A 2014 study compressed 4,096-sample ECG segments from the MIT-BIH arrhythmia database. / It measured compression ratio and reconstruction quality. / A useful compressed signal saves space and keeps an acceptable reconstruction.
Labels: Schematic / ECG segment / Storage / Reconstruction
Screen: Draw one outlined record at left and two output paths, one to a byte-count comparison and one to a quality gauge. Omit gauge scales and results. Moves: tiles traverse an encoder and decoder left to right.
Steps: Hold the unencoded record at the input and both output frames empty. > Slide the record outline into the encoder in 1 s. [Text 1] > Move the compressed outline to the byte-count frame and send a copy through the decoder to the quality gauge in 2 s. [Text 2] > Bring the reconstructed outline next to the source outline and hold both results unscored. [Text 3]
Data: E61
Why here: The case makes storage size and acceptable distortion two separate quantities to check.
Talk: The reported segment length is 4,096 samples. | This slide concerns the compression evaluation. | Watermark embedding is a separate part of the paper. Here we follow the compression and recovery measurements.

## 178. `wavelet-compression-analogy` topic 4, analogy, 1 min (ends at 254)
**A packing list can record just the occupied slots.**
Text: The slot map tells the unpacker where the parts go.
Labels: Schematic / Slot map / Packed parts
Remember: Values and their positions both count when you measure compressed storage.
Screen: Use an eight-slot tray, two orange blocks and a blue reusable slot map. A hand transfers occupied blocks to a smaller box. Moves: blocks lift clear of their recesses before moving along a short horizontal path into the box.
Steps: Hold the two blocks in slots 1 and 6 and leave the box empty. > Lift both blocks into the small box over 2 s. Move the two matching blue position pegs onto the slot map. [Text 1] > Follow the slot map to return each block into its recess and leave the remaining slots empty. [Remember]
Data: illustration
Why here: Blocks map to saved nonzero coefficients and the slot map gives their positions.
Talk: Point to the position pegs. | Metadata also takes space. | Dropping a nonzero block would make that slot impossible to restore exactly.

## 179. `wavelet-compression-definition` topic 4, definition, 1.5 min (ends at 255.5)
**Include position information in the compression ratio.**
Text: Signal compression uses fewer coded bytes to represent a signal. / Ratio = original bytes ÷ coded bytes. / 8 ÷ 3 ≈ 2.67.
Labels: Schematic / Original bytes / Coded bytes
Remember: A sparse coefficient list saves space only when its full code takes fewer bytes.
Screen: Use eight grey unit-byte squares at left and on the right a blue mask square plus two orange signed-value squares. A bracket compares counts on a ruler 0–8 bytes. Moves: squares slide from their rows into count groups.
Steps: Hold all squares in two rows with both count brackets empty. > Move the coded pieces into a contiguous three-byte packet, with the mask first in blue. [Text 1] > Slide copies of the left and right bracket counts into the numerator and denominator respectively. [Text 2] > Land 2.67 at the bottom of the ratio and hold both counted groups. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Make the coding denominator include positions and the saved values in a small fixed-format example.
Talk: Use one byte per original sample. | Assume the length, basis, order, and coding layout are fixed and known. | The three coded bytes include one mask and two signed coefficients.

## 180. `wavelet-compression-signal` topic 4, signal, 2 min (ends at 257.5)
**Two stored values can rebuild this eight-sample record.**
Text: With only two nonzero coefficients, the mask and values take 3 bytes. / The decoder restores the input exactly in this example.
Labels: Schematic / Input / Mask and values / Rebuilt
Remember: Coding zeros by position can save storage without losing information.
Screen: Use x=[4,4,4,4,2,6,4,4] on 0–7 ms, 0–7 units. Coefficient order [a3,d3,d2₀,d2₁,d1₀,d1₁,d1₂,d1₃] gives [4,0,0,0,0,0,−2,0]. Moves: a leading point advances at 4 samples/s. Then squared byte tiles slide across the middle lane.
Steps: Trace the dark input left to right and assemble its eight coefficients above a blank mask. > Scan coefficients left to right and set the matching mask positions to 1 only at the first and seventh slots. Slide the mask byte and the values 4 and −2 through the packet slot. [Text 1] > Unpack the three squares, fill zeros at unmarked positions and run the inverse tree. Draw the eight recovered samples left to right on the original axes. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Show an executable toy coding and decoding path with overhead explicit.
Talk: Count mask bit positions from the left in the declared order. | Both nonzero coefficients are exact signed integers. | A different input may require more bytes.

## 181. `wavelet-compression-before-after` topic 4, before_after, 1.5 min (ends at 259)
**Saving one more byte can flatten a real change.**
Text: Keep both coefficients: 3 bytes and exact recovery. / Keep only 4: 2 bytes, but samples 2 and 6 become 4.
Labels: Schematic / Exact recovery / Smaller packet
Remember: Extra savings from dropping a nonzero coefficient come with reconstruction error.
Screen: Use the last input on aligned 0–7 ms, 0–7 unit charts. Exact packet has three byte squares. Below it the smaller packet has one mask and one value byte. Moves: packet tiles feed the decoder and a leading point draws each result in 2 s.
Steps: Feed the three tiles through the decoder and draw the exact trace, including the dip and rise at 4 and 5 ms. [Text 1] > Slide the −2 value tile out, reset its bit to zero and feed the two remaining tiles through the inverse tree. > Advance the blue point along the flattened record. Keep the exact trace in grey on the same axes and hold on the changed pair. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Distinguish exact sparse coding from a lossy retention choice using the same record.
Talk: Point to values 2 and 6 at times 4 and 5 ms. | Both move towards their pair mean, 4. | A transient detector might care about losing that local change.

## 182. `wavelet-event-detection-why` topic 4, why, 1 min (ends at 260)
**Why learn transient detection? A line recorded a switching event.**
Text: A 2007 Brazilian transmission-line study analysed actual current records. / Figure 3 shows a capacitor-switching event. / Local detail energy helps locate the short change in a long trace.
Labels: Schematic / Transmission line / Capacitor switch / Detail energy
Screen: Draw a line and one capacitor-switch contact, with an unscaled time rail below and an energy-analysis slot. No voltage, amplitudes or trigger time. Moves: the switch closes, then a schematic record cursor advances.
Steps: Start with the schematic switch open and the record rail empty. > Advance the record cursor left to right under the circuit over 1 s. [Text 1] > Close the hinged contact and mark the event on the rail immediately as the cursor passes. [Text 2] > Move a record tile from the rail into the detail-energy analysis slot and hold. [Text 3]
Data: E46
Why here: The switching example illustrates why local energy is worth reading along the time axis.
Talk: Refer to Figure 3 for the actual current record. | The contact animation identifies the kind of event. | A separate teaching trace will show the detector calculation.

## 183. `wavelet-event-detection-analogy` topic 4, analogy, 1 min (ends at 261)
**A wheel kicks up as it meets a step.**
Text: The kick is brief even when the wheel stays on the higher road.
Labels: Schematic / Road step / Orange suspension
Remember: A short-lived detail response can mark a change that persists in the signal.
Screen: A bicycle with orange front fork suspension rolls along a blue road that steps up at a fixed point. Moves: the front wheel turns and contacts the edge before the fork compresses, then the bicycle settles onto the raised section.
Steps: Start with the bike two wheel widths left of the step and the fork extended. > Roll forward slowly over 2 s. Let the wheel contact the step before the fork compresses. [Text 1] > Complete the climb and let the fork extend back as the wheel rolls onto the level upper road. [Remember]
Data: illustration
Why here: The raised road maps to a signal step and the brief fork motion maps to a local detail response.
Talk: Look at the contact point before the fork reacts. | A wheel has inertia and suspension. The filter simply compares nearby samples. | Now use the magnitude of a signed change to locate a candidate.

## 184. `wavelet-event-detection-definition` topic 4, definition, 1.5 min (ends at 262.5)
**Local detail energy marks where a sample pair changes.**
Text: Wavelet event detection marks intervals with strong local changes. / E=d² for one detail d. / [2,6] gives d=−2 and E=4.
Labels: Schematic / Detail d / Local energy E
Remember: Energy locates a candidate interval. Check the raw signal to identify the event.
Screen: Put stems 2 and 6 units at 2 and 3 ms, with an orange signed detail lane −2 to 2 and blue energy lane 0–4. Moves: the sample cursor advances from 2 to 3 ms before the detail and energy marks are drawn.
Steps: Hold the point at 2 ms and leave both output lanes blank. > Move to the higher sample at 3 ms and extend an orange bracket across the pair. [Text 1] > Drop the signed detail to −2 and slide its magnitude into both sides of a blue square. [Text 2] > Raise the square area marker to 4 under the same pair and pause at that interval. [Text 3] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Connect the sign-independent score to the local segment that produced it.
Talk: Many event rules sum squared details over several coefficients. | The toy rule uses one coefficient. | An isolated peak needs context before assigning it a cause.

## 185. `wavelet-event-detection-signal` topic 4, signal, 2 min (ends at 264.5)
**The energy peak lines up with the step.**
Text: Pair energies are [0,4,0,0]. / The largest response is at the pair spanning 2–3 ms.
Labels: Schematic / Input / Local energy
Remember: Use the time support of the large coefficient to locate the change in the original record.
Screen: Plot samples [2,2,2,6,6,6,6,6] on 0–7 ms and 0–8 units. Align the blue energy stems to pair centres below on 0–4. Moves: a leading point draws the top trace at 4 samples/s.
Steps: Hold the point at 0 ms with the energy plot empty. > Advance through all eight samples. Draw an energy stem only after its pair completes, ending at [0,4,0,0]. [Text 1] > Move a blue bracket up from the high energy stem to the two samples at 2 and 3 ms. Hold the raw change and its location. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Connect the detector output to a short interval in the measured variable of interest.
Talk: A sustained step gives a brief response in this example. | Some short events last several sample intervals. | Test a shift because the pair grid is fixed.

## 186. `wavelet-event-detection-limits` topic 4, limits, 1.5 min (ends at 266)
**A one-sample shift can move an edge between pairs.**
Text: [2,2,6,6] gives two zero pair details. / The shifted pair [2,6] gives −2.
Labels: Schematic / Fixed pair grid / Shifted pair grid / Detail value
Remember: Downsampling can make the detection sensitive to alignment between the event and the analysis grid.
Screen: Draw [2,2,6,6] on 0–3 ms with amplitudes 0–6. Dark pair brackets are [0,1] and [2,3]. A blue bracket for the shifted pair spans [1,2] after it moves. Moves: one point traces the four samples in 2 s, followed by sliding pair brackets.
Steps: Trace the step left to right with both bracket grids initially offscreen. > Slide in the fixed brackets and pass each flat pair to the orange detail row. Land both stems at 0. [Text 1] > Slide one bracket by 1 ms to span the middle two samples. Lower its orange stem to −2 at the centre of the step. [Text 2] [Remember]
Data: synthetic: illustrative teaching samples, not measured
Why here: Expose a failure path of first-level decimated Haar detection and a way to diagnose it.
Talk: The edge remains visible in the raw samples. | This failure concerns the first level and this alignment. | A shifted or undecimated analysis can be compared in practice.

## 187. `compare-transforms-outline` topic 5, outline, 1 min (ends at 267)
**Comparing FFT, STFT and wavelets**
Text: Choose the method by the question: global, local, or multi-scale. / Compare results on the same data and report the cost of the wavelet analysis.
Screen: Use the house outline with topic 5 current, completed cards at full opacity and topic 6 at 40%. The current drawing pairs a full-record spectrum with a time-local map.
Steps: On arrival show the current card with its two approved take-home lines and keep the roadmap order.
Data: illustration
Why here: Connect the methods already taught to the questions students will use to choose among them.
Talk: Use one record to compare what each view answers. | Point to the spectrum and the time-local map. | Start by asking which view can tell what happened first.

## 188. `global-local-replay` topic 5, analogy, 1 min (ends at 268)
**An average speed can hide a change along the route.**
Text: Both carts travel the same distance in the same time. / The gate shows which cart moves faster there.
Labels: Schematic / Whole route / Midpoint gate
Remember: A whole-record summary can agree even when the order of events differs.
Screen: A blue square cart and orange round cart enter separate left-to-right tracks, with midpoints and end flags aligned. A mechanical gate counter clocks each cart halfway along. Moves: on each replay the carts roll for 4 s, exchanging their faster and slower halves while their speed changes smoothly near the midpoint.
Steps: On arrival blue rolls fast and orange slow from the left flags toward the midpoint. Each nose trips its own gate arm and freezes its gate clock. Hold the unequal times. > Both carts continue, blue slowing and orange speeding up. Their axles reach the right flags together at 4 s and the whole-route indicators settle together. [Text 1] > Replay just the approach to the gate at half speed. Hold with the first arm down and the second still up, then let the second arm fall. [Text 2] [Remember]
Data: illustration
Why here: Whole-route average stands for a record summary. The midpoint gate stands for attaching a result to a part of the record.
Talk: Follow the front axle of each cart. | The same finish time gives the same average speed. | The speed gauge senses a cart directly. Signal analysis estimates frequency from several samples.

## 189. `global-local-span` topic 5, definition, 2 min (ends at 270)
**Global analysis uses the full record. Local analysis uses a part.**
Text: N samples at rate fₛ span T = N/fₛ. / At 32 samples/s, 64 samples span 2 s. A 32-sample window spans 1 s.
Labels: Samples / Time (s) / Schematic
Remember: To locate a change, keep the position of each window with its result.
Screen: Place 64 navy sample ticks above a 0–2 s time ruler. Below, use an indigo whole-record bracket and teal movable local bracket. Moves: aligned jaws open to the ends of the selected span, and the counted ticks supply the numerator.
Steps: On arrival a sampling point draws the 64 navy ticks from 0 toward 2 s in 2 s. > Open the indigo jaws across the complete ruler, 0–2 s. Carry N and fₛ from the ruler into the fraction. [Text 1] > Close the teal jaws over the first 32 ticks, from 0 to 1 s. Carry 64 and 32 in turn to the numerator at the same rate, then place 2 s and 1 s under their brackets. [Text 2] > Slide the teal jaws from 0–1 s to 1–2 s in 1 s with the width locked. Keep the full bracket fixed. [Remember]
Data: synthetic: 64 sample positions at 32 samples/s.
Why here: The movable bracket makes the span and its position two different properties.
Talk: T is the observation interval, with its right edge one sample step after the last selected sample. | N counts samples and fₛ is samples per second. | A local estimate has a time location even if the window width stays the same.

## 190. `global-local-tone-order` topic 5, signal, 1.5 min (ends at 271.5)
**Reversing the tones preserves FFT magnitude and swaps their times.**
Text: The full-record FFT magnitudes coincide. / The STFT puts each dominant tone in its own second.
Labels: Original / Reversed / Time (s) / Frequency (Hz) / Schematic
Remember: Use a whole-record spectrum for overall content and a local view for when content changes.
Screen: Stack original and reversed 0–2 s blue and orange traces at −1 to 1 units. At right, reuse one panel for FFT stems at 0–16 Hz and then STFT tone marks. Compare magnitudes with identical normalization. Moves: both sample heads advance at one signal second per wall second.
Steps: On arrival both heads advance from 0 to 2 s, drawing 4 then 8 Hz in blue and 8 then 4 Hz in orange. > After the final samples, raise blue magnitude stems at all FFT bins from their baseline over 1 s. Raise hollow orange stems around the same values. [Text 1] > Replace the right panel with the time plot. Step both non-overlapping rectangular windows from 0–1 s to 1–2 s and move each strongest positive-frequency dot from its first window centre at 0.5 s to the second at 1.5 s. [Text 2] [Remember]
Data: synthetic: two one-second tones sampled at 32 Hz; x[n] = cos(2π f (n + 0.5)/32), f = 4 Hz for n = 0–31 and 8 Hz for n = 32–63.
Why here: The reversal changes ordering while holding the whole-record magnitude constant, so the difference isolates what the time coordinate adds.
Talk: The FFT still contains phase. The comparison uses magnitude only. | Both records have the same sample count and are exact time reversals. | A window can time-stamp a result only as finely as the view supports.

## 191. `fixed-scaled-aperture` topic 5, analogy, 1 min (ends at 272.5)
**One frame stays fixed while another changes width.**
Text: The rigid frame keeps its width. / The folding frame opens for the wide pattern and closes for the small one.
Labels: Schematic / Rigid frame / Folding frame
Remember: With several widths, short and long structures can be inspected on their own time scales.
Screen: A paper strip moves right to left beneath two charcoal stencils, one blue rigid rectangle and one teal hinged aperture. The strip carries a row of broad grey arcs followed by closely spaced orange arcs. Moves: the strip advances at one marked interval per second, with the teal hinge folding around its centre.
Steps: On arrival broad arcs pass the two closed frames. The rigid frame stays as drawn. [Text 1] > As another broad arc enters, turn the teal hinge outward so both sides of the arc fit. Hold the rigid frame fixed. > When the small orange arcs enter, fold the teal hinge inward toward its centre, stopping around one orange arc. [Text 2] [Remember]
Data: illustration
Why here: The strip stands for a record. The rigid and folding openings stand for a fixed window and for comparing wavelets of different time widths.
Talk: Track what fits inside each opening. | The aperture represents time extent. | A CWT tests several scales at each eligible location. This frame does not decide how a CWT samples scales.

## 192. `fixed-scaled-span` topic 5, definition, 1.5 min (ends at 274)
**The STFT keeps its window width. The CWT changes wavelet width.**
Text: The STFT uses one chosen window length per run. / Doubling scale doubles the time width. / A wavelet 0.25 s wide at scale 1 is 0.50 s wide at scale 2.
Labels: Time (s) / Schematic
Remember: Changing the wavelet scale gives a different time width at the same location.
Screen: Place a blue 0.50 s window and a compact schematic teal wavelet on separate 0–2 s rulers. Mark the teal wavelet’s width using the same feature of the shape at both scales. Moves: the window travels right unchanged and the teal wavelet stretches about its centre.
Steps: On arrival sweep the blue window from 0–0.50 s to 1.50–2 s in 2 s. Its jaws remain 0.50 s apart. [Text 1] > Centre the teal wavelet at 1 s. Extend its endpoints from 0.875 and 1.125 s to 0.75 and 1.25 s, drawing the whole wavelet wider in 1 s. [Text 2] > Carry the original width 0.25 s and scale factor 2 to a multiplication below the rulers. Land the 0.50 s result under the widened wavelet. [Text 3] [Remember]
Data: illustration
Why here: Showing feature-to-feature width separates dilation from translation without using a misleading rectangular CWT window.
Talk: All widths use the same width convention for the same mother wavelet. | The diagram describes time width. It leaves normalization of wavelet amplitude to the earlier CWT topic. | The same scale set is usually tested across the record.

## 193. `fixed-scaled-slow-and-brief` topic 5, signal, 1.5 min (ends at 275.5)
**A long window contains more slow cycles and more surrounding time.**
Text: The 1 s window holds two slow cycles. / The 0.25 s span holds half a slow cycle and all four burst cycles.
Labels: Time (s) / Amplitude / Schematic
Remember: Short spans favour timing. Longer spans give slow oscillations more time to show themselves.
Screen: Use a 0–2 s stack with a navy 2 Hz tone at amplitude 1 and a cyan 16 Hz burst from 1 to 1.25 s also at amplitude 1. Blue fixed and teal small/large width outlines share a centre. Moves: plotted heads advance right at 0.5 signal s per wall s, then widths change about 1.125 s.
Steps: On arrival draw both traces left to right, starting the cyan burst at 1 s and ending it at 1.25 s. > At 1.125 s extend the blue outline to 0.625–1.625 s; draw full-cycle arcs on the navy trace. Bring up the teal outline at 1–1.25 s and underline its half slow cycle. [Text 1] > Hold the long blue outline. Trace the four cyan cycles inside the short teal outline and leave both brackets aligned to the same centre. [Text 2] [Remember]
Data: synthetic: 2 Hz unit tone and gated 16 Hz unit tone, illustrated continuously from 0 to 2 s.
Why here: Counting cycles shows what extra time buys for the slow tone, while the burst makes that same extra time visible.
Talk: This is a span comparison, not a computed spectrogram or scalogram. | The narrow span isolates the burst in this illustration. Its suitability for estimating frequencies still depends on the wavelet and the task. | A fixed STFT can use a different length on another run.

## 194. `compute-budget-why` topic 5, why, 1 min (ends at 276.5)
**Why learn computational considerations? Motor analysis hit a resource limit.**
Text: In a 2020 asynchronous-motor vibration study, scalogram calculation increased computation time. / The computer ran short of training resources with 3,000 measurement samples. / Budget for preparing the transform and training on its outputs.
Labels: Schematic / Scalogram calculation / Training resources
Screen: Show a grey sample stack on the left, a teal scalogram grid in the middle and a red outlined computer on the right. Draw a workflow schematic without time, memory or progress axes. Moves: the current workflow step is traced left to right, with the training path stopping at the computer.
Steps: On arrival move a teal trace along the sample-to-scalogram path over 2 s, then stop at the scalogram stack. Show the reported longer calculation without assigning a duration. [Text 1] > Move the study’s 3,000 label with the input stack along the workflow. At the computer, the red path stops at its outer border. Keep the raw count attached to the measurement inputs. [Text 2] > Send one annotation line back along the grid outline and another around the computer border, highlighting the two separate places to budget. Hold the reported limit. [Text 3]
Data: E62
Why here: This case identifies time spent preparing the transform and a separate training resource constraint.
Talk: The condition was the study’s asynchronous-motor vibration workflow. | The 3,000 count describes measurement samples in the study. It does not say each scalogram had 3,000 pixels. | No threshold for a different computer or training setup follows from the report.

## 195. `compute-budget-trays` topic 5, analogy, 1 min (ends at 277.5)
**A tray needs one space for every row and column position.**
Text: A new row adds another full strip of spaces. / Doubling the rows doubles the spaces at the same width.
Labels: Schematic / Time slots / Scale rows
Remember: At a fixed number of times, every added scale adds another full row of outputs.
Screen: A navy tray with four moulded recesses across starts with two rows. Teal rails let a second two-row segment roll straight in from the right, stop at a latch and seat flush. Moves: a filling head steps across one recess at a time and drops a plug vertically before moving to the next row.
Steps: On arrival travel across the two original rows, putting one plug into each recess. > Roll the rail-mounted segment into the latch and fill its first added row from left to right. [Text 1] > Fill the final added row and hold the two equally sized groups of occupied recesses. [Text 2] [Remember]
Data: illustration
Why here: The recesses stand for stored transform values. Row count stands for the number of scales and columns stand for evaluated times.
Talk: Follow the fill head as it completes one row. | Adding a row adds a value at each time position. | Real transform computation has overheads and can reuse work. The tray counts outputs only.

## 196. `compute-budget-grid` topic 5, definition, 2 min (ends at 279.5)
**A stored CWT grid grows with both time positions and scales.**
Text: Grid entries = time positions × scales. / 8 positions × 4 scales = 32 entries. / With 4 bytes per entry, the grid uses 128 bytes.
Labels: Time positions / Scales / Schematic
Remember: Multiply time positions by scales and bytes per value to estimate grid storage.
Screen: A 0-to-8 horizontal time-position ruler and 4 scale rows sit left of a byte tally. Put teal cells in the grid and grey groups of four byte marks in the tally. Moves: one cursor scans across each row and deposits one group of four marks per entry.
Steps: On arrival the teal cursor passes along eight outlined time positions. > Repeat for four rows, shifting one row down at each turn. Carry the column count and row count to the multiplication. [Text 1] > Seat the product 32 beside the completed grid. [Text 2] > Move 32 teal counts to the storage tally in groups of eight, leaving 128 grey marks and the byte total. [Text 3] [Remember]
Data: synthetic: 8 positions, 4 scales and one 32-bit float per entry.
Why here: Output count gives a concrete memory estimate while leaving runtime to measurement.
Talk: This counts stored real values, for example a scalogram with one 32-bit float per cell. | Retained complex coefficients, temporary arrays and training state can add storage. | A finer grid may help the task and should be tested against the budget.

## 197. `compute-budget-shared-record` topic 5, signal, 1.5 min (ends at 281)
**The same 64 samples can produce outputs of very different sizes.**
Text: A real FFT can store 33 unique bins. / A decimated Haar DWT keeps 64 numbers. / A CWT magnitude grid with four scales stores 256 values.
Labels: Real FFT / Haar DWT / CWT grid / Schematic
Remember: Compare bytes and measured runtime on the target hardware alongside the quality of the answer.
Screen: Draw the navy 0–2 s tone record across the top. Below, put three stacked output footprints: indigo bins 0 through 32, navy Haar tree with 32 detail and 32 approximation leaves for one level, and a 64-column teal grid with four rows. Moves: the trace head completes in 2 s before the scene visits each footprint in order.
Steps: On arrival draw the input from 0 to 2 s at amplitudes −1 to 1, with the two tones separated at 1 s. > Build the FFT footprint outward from bin 0 to bin 32. Let the rightmost bin seat at Nyquist, then hold. [Text 1] > Route each adjacent pair of input stems through the Haar split. One average and one difference per pair land side by side. [Text 2] > Sweep each CWT row of positions left to right in scale order, stacking all four rows. Keep the footprints visible with their own counts. [Text 3] [Remember]
Data: synthetic: two one-second tones sampled at 32 Hz; x[n] = cos(2π f (n + 0.5)/32), f = 4 Hz for n = 0–31 and 8 Hz for n = 32–63.
Why here: Counts under stated configurations make redundancy visible without comparing unlike outputs as if they occupied identical memory.
Talk: The FFT count includes DC and Nyquist and counts bins, which can be complex. | Haar can recurse on the approximation with the same total coefficient count. | These footprints mark stored positions, not calculated amplitudes. An STFT stores one set of bins per window and cost changes with hop and FFT length.

## 198. `wavelet-limits-why` topic 5, why, 1 min (ends at 282)
**Why learn wavelet advantages and limitations? ECG quality varied.**
Text: A 2021 study compressed ECGs using two algorithms, including wavelet-based SPIHT. / Across 125 CSE records, pathological ECGs generally reconstructed with lower quality. / Check which signal features survive compression.
Labels: Schematic / CSE records / Reconstruction quality
Screen: Show one grey CSE record stack feeding a schematic compressor/reconstructor loop. After the loop, the assessment routes two grey stacks, one with a solid blue tab and one with a hatched amber tab, into a comparison tray. Moves: records feed to the study path, then the tray travels down to the quality comparison.
Steps: On arrival feed the grey record-stack icon through the compression and reconstruction loop from left to right over 2 s. Keep waveforms and performance scales off the slide. [Text 1] > Bring the labelled 125-record input into view at the loop entrance. At the output route the two labelled categories to the assessment stage, where the amber tab receives the lower-quality annotation. [Text 2] > Trace the path backwards from assessment to reconstruction in 1 s, holding on the reported comparison. [Text 3]
Data: E49
Why here: This case exposes the limit of a useful wavelet operation: keeping storage small can leave some records less faithful after reconstruction.
Talk: CSE is the Common Standards for Quantitative Electrocardiography database. | The wavelet-based algorithm is SPIHT. Quality differed on most tested metrics, with fixed compression efficiency in the SPIHT comparison. | The slide shows the grouped study result. It shows no individual ECG or clinical outcome.

## 199. `wavelet-limits-packing` topic 5, analogy, 1 min (ends at 283)
**A reduced map can lose a small but important mark.**
Text: The main route still fits on a small copy. / A small turn can fall below the copier’s detail.
Labels: Schematic / Full map / Small copy
Remember: Judge a reduced representation by the details the task still needs.
Screen: A flat paper map has a wide blue route with one short orange hairpin. A copier scans the paper from top to bottom and prints a reduced version on a short strip. Moves: the scanner sweeps down steadily, and the output strip advances from the slot as its coarse marks print.
Steps: On arrival the scanner travels down three quarters of the original map. Feed the first part of the small copy out with the broad blue route intact. [Text 1] > Run the scanner over the tiny orange hairpin. The printed stroke bridges that turn at the coarse resolution. Stop both sheets with the turn aligned. [Text 2] [Remember]
Data: illustration
Why here: The broad route stands for retained structure, the hairpin for a small task-relevant feature and reduced detail for changed reconstruction.
Talk: Track the orange turn from the original to the copy. | An output can preserve the main shape and still lose an important local detail. | A wavelet codec changes coefficients. It does not shrink a page or always erase fine details.

## 200. `wavelet-reconstruction-error` topic 5, definition, 2 min (ends at 285)
**Reconstruction error measures the change at each sample.**
Text: Absolute error = |original value − reconstructed value|. / If 2 comes back as 1, the absolute error is 1 unit.
Labels: Original / Reconstruction / Amplitude / Schematic
Remember: Check reconstruction error at the feature you need to preserve.
Screen: Draw navy and teal markers at the same time position on a vertical 0–2 amplitude ruler. A black measuring brace is folded at zero below the ruler. Moves: the teal marker descends from 2 to 1 and the brace extends between the sample values.
Steps: On arrival place both markers at 2, with the navy origin and teal return distinguished by filled and hollow shapes. > Drop the teal return to 1 and span the vertical gap with the brace. [Text 1] > Carry the two values into the absolute difference and move the result back beside the brace. [Text 2] > Replay the teal return rising to 2, closing the brace to zero at the matched sample. [Remember]
Data: synthetic: original amplitude 2 units and reconstructed amplitude 1 unit at one sample.
Why here: Measuring at the same time makes the cost of a lost peak concrete.
Talk: This is one simple error measure. Some applications also score the feature or shape explicitly. | Absolute error is nonnegative and uses the original amplitude unit. | Zero at one sample says nothing about another sample.

## 201. `wavelet-limits-peak` topic 5, before_after, 2 min (ends at 287)
**The same coefficient rule can preserve a plateau and flatten a peak.**
Text: Both first pairs have average 1. / Dropping both pair differences keeps the plateau and halves the sharp peak.
Labels: Sample index / Amplitude / Schematic
Remember: A compact wavelet result can preserve broad shape while losing a peak the task depends on.
Screen: Stack original sample stems [1,1,0,0] in blue and [0,2,0,0] in orange, indices 0–3, amplitudes 0–2. Use one-level Haar with pair average and half-difference. Moves: a time point traverses both records from sample 0 to 3 in 2 s, then hollow reconstructed stems move under the fixed originals.
Steps: On arrival draw the blue plateau and then the orange peak with the same axes. > Pull the equal averages from the first pairs into the centre above each pair. Hold the original zero second pairs. [Text 1] > Set the half-differences to zero. Slide the hollow orange stems at indices 0 and 1 to amplitude 1, while hollow blue stems remain at their matched heights. [Text 2] [Remember]
Data: synthetic: two four-sample records [1,1,0,0] and [0,2,0,0]; one-level Haar pair averages and half-differences.
Why here: An example with equal averages and two shapes isolates the reason why a shared coefficient rule is sometimes suitable and sometimes costly.
Talk: Both records reconstruct to [1,1,0,0] in this example. | DWT analysis and synthesis can recover the original with all coefficients retained. The change here comes from discarding all pair differences. | Discuss what peak height or pointwise error would say about this setting.

## 202. `wavelet-limits-comparison` topic 5, limits, 1.5 min (ends at 288.5)
**Each representation trades away something the others can keep.**
Text: FFT magnitude summarizes frequency without onset time. / STFT keeps timing with one chosen window width. / Wavelets use several widths. Shape, boundaries and retained coefficients affect interpretation.
Labels: Whole record / Fixed width / Several widths / Schematic
Remember: Choose the representation that keeps the feature visible and check its limits on the same record.
Screen: Reuse the original 0–2 s record in a navy strip and place three vertically stacked result areas below. Use indigo spectrum, blue sliding window and teal wavelet outlines. Moves: the head completes the left-to-right trace in 2 s, then drives the three reading modes in sequence.
Steps: On arrival draw both tones with a visible switch at 1 s. > Collapse the FFT display’s time bracket onto the single whole-record magnitude view. Place the two target-frequency marks on the same frequency ruler. [Text 1] > Move a 1 s blue window from the first second to the second. Its result follows the window centre, with the bracket width locked. [Text 2] > Dilate the teal wavelet about the same centre, then sweep a wider outline toward the right edge and hatch the part extending beyond the record. [Text 3] [Remember]
Data: synthetic: two one-second tones sampled at 32 Hz; x[n] = cos(2π f (n + 0.5)/32), f = 4 Hz for n = 0–31 and 8 Hz for n = 32–63.
Why here: The common input shows what each choice keeps visible. The boundary hatch prompts caution instead of suggesting a perfect wavelet view.
Talk: This slide compares representational strengths. It does not compare timing accuracy on measured signals. | A local method still mixes behaviour inside its analysis span. | Padding and wavelet width determine how strongly the edge can influence coefficients.

## 203. `method-selection-why` topic 5, why, 1 min (ends at 289.5)
**Why learn to select a method? A bearing study chose wavelets by dataset.**
Text: A 2022 bearing study analysed vibration from two damage datasets. / One used artificial damage. The other used accelerated-life damage. / The authors selected a mother wavelet separately for each dataset.
Labels: Schematic / Artificial damage / Accelerated-life damage
Screen: A schematic Paderborn bearing rig feeds two separate outlined data paths. Use a navy rotating shaft with one marked inner ring and two labelled dataset lanes downstream. Moves: the shaft rotates at one turn per animation second, while the dataset markers travel one at a time to their own selection endpoints.
Steps: On arrival turn the bearing in place and move both dataset markers toward their split as the rig sketch gives way to the data paths. [Text 1] > Route the square navy marker down the artificial-damage lane and the round teal marker down the accelerated-life lane. [Text 2] > Move each marker to its own wavelet symbol and halt the lane on that choice. Keep both paths separate and omit outcomes or performance scores. [Text 3]
Data: E63
Why here: Separate selection within one application shows why the analysis must fit the data and task.
Talk: The datasets came from the Paderborn test rig. The paper was published in 2022. | For these two sets the paper reports biorthogonal 3.1 for artificial damage and biorthogonal 2.2 for accelerated-life damage. | This case concerns mother wavelet selection within a method. The following slides broaden the decision to choice of transform.

## 204. `method-selection-lens` topic 5, analogy, 1 min (ends at 290.5)
**Choose the view that answers the question.**
Text: A wide view keeps the whole platform in frame. / A close view follows the latch as it turns.
Labels: Schematic / Wide view / Close view
Remember: Start with a method that answers the task, then compare settings on representative records.
Screen: A camera on a fixed tripod faces a small hinged gate on the right end of a broad train platform. Show the main simulated view through the camera: first the whole platform, then the gate. Moves: the gate pivots 90° on its hinge in 2 s, and a lens ring turns to narrow the camera view before the close replay.
Steps: On arrival open the gate through 90° while the wide view keeps the left and right platform ends visible. [Text 1] > Close the gate in reverse, turn the lens ring a quarter-turn, then open the gate again. Hold the closer frame with the latch visible. [Text 2] [Remember]
Data: illustration
Why here: The photographed subject stands for the record, the lens for analysis settings, and the required view for the task.
Talk: Choosing a wavelet is like choosing a camera lens. Start with a standard one. | Use the wide view to see the setting and the close view to see the motion of a small part. | The lens changes a field of view. Transforms change how signal features are represented and can be compared on the same stored data.

## 205. `method-selection-timing-error` topic 5, definition, 2 min (ends at 292.5)
**Choose a score that measures the answer you need.**
Text: For timing, error = |estimated time − reference time|. / An estimate of 1.50 s for an event at 1.25 s gives 0.25 s error.
Labels: Reference / Estimate / Time (s) / Schematic
Remember: Use a score tied to the task and a reference that can be checked.
Screen: Set a 0–2 s ruler below a navy reference event and a teal estimated cursor. A lightweight black brace joins the two marks. Moves: the reference pointer reaches 1.25 s, then a second cursor stops at 1.50 s and pulls the brace open.
Steps: On arrival advance the reference cursor from 0 to 1.25 s over 1 s and lock it. > Bring the estimate cursor from 0 to 1.50 s, with the brace extending between the two stop points. [Text 1] > Move the two times into the expression and bring the 0.25 s result back to the brace. [Text 2] > On a reset check move the estimate back to 1.25 s and contract the brace to show a zero-error reference case. [Remember]
Data: synthetic: event reference 1.25 s and estimated time 1.50 s.
Why here: An explicit target lets students compare methods by a task outcome they can check.
Talk: Use a trusted event time, for example an independently logged trigger. | If you want overall power or reconstructed fidelity, use another score. | Compare error on several representative records and record time and memory separately.

## 206. `method-selection-timing-replay` topic 5, signal, 1.5 min (ends at 294)
**Window width changes the time reported for the same impulse.**
Text: The 1 s window reports 1.50 s. Error: 0.25 s. / The 0.50 s window reports 1.25 s. Error: 0 s here.
Labels: Time (s) / Reference 1.25 s / Schematic
Remember: Time a known event, then repeat on moved events and representative noise before choosing a setting.
Screen: Plot 16 stems from n = 0 to 15 at 8 samples/s on a 0–2 s navy ruler, with one unit impulse at n = 10. Show blue one-second and teal half-second non-overlapping rectangular windows, aligned left at t = 0. Moves: each window scans one width per second and leaves a centre mark only where it captures signal energy.
Steps: On arrival draw the stems left to right with a point leading, setting the black reference at 1.25 s as the impulse is drawn. > Slide the blue window from 0–1 s to 1–2 s. When it covers the impulse, lower its centre flag to 1.50 s and extend the error brace. [Text 1] > Scan the teal window through 0–0.50, 0.50–1, 1–1.50 and 1.50–2 s. Keep the maximum-energy window’s centre at 1.25 s and let its brace shrink to zero. [Text 2] [Remember]
Data: synthetic: length-16 impulse record, fₛ = 8 samples/s, x[10] = 1 and zero elsewhere.
Why here: A common event and scoring rule make it possible to compare two window settings without claiming one wins for every task.
Talk: Report the centre of the interval with the greatest sum of squared samples, which can also be computed from rectangular STFT frames by Parseval. | Here the impulse lands exactly at the half-second window centre. Moving it within the window changes its true time without moving the label. | A sample peak detector is a sensible reference method in this easy, noiseless example.

## 207. `method-selection-workflow` topic 5, method, 1.5 min (ends at 295.5)
**Start with the question and compare settings on equal terms.**
Text: Overall tones: FFT. Change over time: STFT. Several time widths: CWT. / Editing followed by reconstruction: try DWT. / Compare task score, runtime and memory on the same records.
Labels: Schematic / Whole record / Local / Several widths / Reconstruct
Remember: Choose on the answer and the budget using the same evaluation conditions.
Screen: A navy input ribbon leads to a four-way mechanical switch and a shared result area. Use indigo FFT stems, a blue fixed STFT window, a teal widening CWT outline and stacked grey DWT pairs. Moves: the switch arm locks on a route before that route animates and hands a result to the same evaluation position.
Steps: On arrival feed the same record into the inlet and stop it at the switch. > Turn the switch through the first three positions in order. Each route animates briefly: spectrum grows upward, window travels, wavelet widens. [Text 1] > Move to the reconstruction route, split one pair then bring both components back to the sample positions. [Text 2] > Return the switch to the inlet and move the same record along the tested routes again, leaving their evaluation marks in a common tray. [Text 3] [Remember]
Data: illustration
Why here: Students need initial choices and a fair comparison procedure that can overturn them.
Talk: For a power density question, add a PSD estimate in the next sequence. | CWT is a starting view for short and slow features together. DWT suits many editing and reconstruction tasks. | Use the same sampling, record splits and target metric. Tune on validation data and reserve an untouched test when you need a final estimate.

## 208. `complementary-views-scene` topic 5, analogy, 1 min (ends at 296.5)
**A tally and a timeline answer different questions.**
Text: A tally groups objects by type. / The timeline keeps the order they arrived.
Labels: Schematic / Type tally / Arrival order
Remember: One record can support an overall summary and a separate time-local view.
Screen: Orange round parcels and blue square parcels travel down one belt into a scanner. Beneath it, a mechanical two-bin type tally grows upwards while the arrival strip advances to the right. Moves: the belt carries one parcel per second to the scanner and the two displays advance at that same instant.
Steps: On arrival scan two blue squares followed by two orange circles. Each scan raises its matching tally column. [Text 1] > Replay with the orange circles first. Advance the strip one slot per scan, building the reversed colour order, and hold both replays with equal final tallies. [Text 2] [Remember]
Data: illustration
Why here: The tally represents a whole-record summary and the strip represents retention of time. The coloured shapes stand for distinct components.
Talk: Watch the one parcel pass the scanner before its mark lands. | The same events answer both how many and in what order. | Frequency and power are estimated from signal values. Parcels can be counted exactly by type.

## 209. `psd-bin-density` topic 5, definition, 2 min (ends at 298.5)
**Power spectral density expresses power per hertz.**
Text: For one bin, PSD = bin power ÷ bin width. / 0.50 units² ÷ 0.50 Hz = 1.00 units²/Hz. / Bin area gives power.
Labels: Frequency (Hz) / PSD (units²/Hz) / Schematic
Remember: Multiply density by bin width and add over a band to estimate the power in that band.
Screen: A navy 4 Hz cosine at 32 samples/s draws across 0–2 s in a narrow top panel. Below it, a teal one-sided rectangular power-density bin is centred at 4 Hz, spanning 3.75–4.25 Hz. Moves: the trace head draws eight cycles in 2 s, then the bin rises from zero to its density.
Steps: On arrival draw the eight navy cycles at amplitudes −1 to 1 and stop at the end of the record. > Move the bin width of 0.50 Hz from the axis and the bin power of 0.50 units² from the record calculation into the fraction. [Text 1] > Raise the teal bin to density 1.00 units²/Hz and attach the numeric result to its top. [Text 2] > Sweep a hatch across the filled 0.50 Hz base until it covers the whole bin and return 0.50 units² to the power tally. [Text 3] [Remember]
Data: synthetic: unit 4 Hz cosine, 64 samples at 32 samples/s, rectangular window and one-sided scaling.
Why here: The bin area shows why density and power have different units.
Talk: This is a one-sided rectangular-window periodogram of a bin-centred tone. | The mean square of the unit cosine is 0.50 units², and the 2 s record sets bins 0.50 Hz apart. | Power here is mean-square signal amplitude. Other PSD estimators can average several windows to reduce variability.

## 210. `complementary-views-shared-signal` topic 5, signal, 1.5 min (ends at 300)
**The same record supports power, timing and scale comparisons.**
Text: FFT shows tones. PSD shows their power distribution. / STFT places the tones in successive windows. / Wavelet scores depend on the width tested.
Labels: Time (s) / Frequency (Hz) / Schematic
Remember: Use frequency summaries for overall content and local transforms for time or scale.
Screen: Draw the 0–2 s tone record above a changing result panel. This panel shows the 0–16 Hz spectrum and PSD, then the 1 s STFT windows, then 4-sample and 8-sample Haar outlines centred at 1 s. Navy shows samples, blue outlines the STFT windows and teal marks Haar weights. Moves: the shared trace head drives the sequence.
Steps: On arrival draw the two tones from left to right in 2 s and leave a vertical divider at 1 s as a teaching reference. > Raise the FFT stems, then expand the PSD rectangles around the same bins. Use the complete real FFT and one-sided scaling. [Text 1] > Bring the 1 s blue window from 0–1 to 1–2 s and move the dominant mark from 4 to 8 Hz. [Text 2] > Centre the 4-sample teal Haar outline at 1 s. Accumulate signed weighted samples left to right and stop the score at +0.65. Widen to 8 samples, repeat the sum and stop at 0.00. Hold both widths and scores. [Text 3] [Remember]
Data: synthetic: two one-second tones sampled at 32 Hz; x[n] = cos(2π f (n + 0.5)/32), f = 4 Hz for n = 0–31 and 8 Hz for n = 32–63. Haar scores use widths 4 and 8 at the boundary between n = 31 and n = 32.
Why here: Uses the shared input to distinguish a power distribution from event timing while fitting wavelets into the same workflow.
Talk: The one-sided periodogram estimates mean-square power per hertz. Its full-band integral here is 0.50 units². | The STFT assigns the two tones to separate analysis windows. The true switch at 1 s is marked for teaching. | This is a sampled Haar comparison at two scales, without decimation. Use +1/√w on the first w/2 samples and −1/√w on the rest. A zero score at one scale can come from cancellation.

## 211. `pitfalls-analogy` topic 5, analogy, 1 min (ends at 301)
**A local bump is easier to see against the slope.**
Text: The sloping road raises the whole cart. / A short ruler keeps the bump local. A long ruler blends it into the slope.
Labels: Schematic / Road slope / Bump / Reference road
Remember: Account for the background and compare the event at a useful time span.
Screen: A blue cart rolls left to right up an inclined rail with one orange bump. A dashed rail directly below follows the same incline without the bump. A short hinged straightedge and long one pivot from the same centre above the rails. Moves: both cart wheels rotate with travel and the front wheel lifts when it meets the bump.
Steps: On arrival roll the cart up the incline over 2 s. Its axle climbs even before the bump. [Text 1] > Keep the dash-marked rail in view. As the front wheel reaches the bump, hinge the short straightedge down to frame only that local rise. > Pivot the longer straightedge down about the same centre until it spans the whole rail. Hold the bump and both spans together. [Text 2] [Remember]
Data: illustration
Why here: The incline stands for a trend, the bump for a feature, and the straightedge lengths for analysis time spans. The reference rail shows what the background alone would do.
Talk: Watch the axle climb before the front wheel touches the bump. | Keep a span short enough to see the bump you need to compare. | A signal trend usually must be estimated and can overlap a genuine feature. A rail can be inspected directly.

## 212. `pitfalls-detrend` topic 5, definition, 2 min (ends at 303)
**Detrending subtracts an estimated slow background.**
Text: Residual = measured value − estimated trend. / At sample 4, 8 − 4 leaves a residual of 4 units.
Labels: Sample index / Amplitude / Schematic
Remember: Check that detrending removes background while keeping the event you need.
Screen: Draw navy original stems [0,1,2,3,8,5,6,7] on indices 0–7 and amplitudes 0–8. The grey dashed line is the known teaching trend through (0,0) and (7,7). Show teal residual stems on the same axes. Moves: a point draws the input left to right in 2 s and the navy-to-grey gaps lower toward zero to seat the residuals.
Steps: On arrival draw the navy samples with the leading point, followed by the grey trend line. > At index 4 move a bracket between the original stem at 8 and trend at 4, then lower its base to zero without changing length. [Text 1] > Carry those two values to the subtraction and seat the result at the teal stem height 4. [Text 2] > Sweep the subtraction over the remaining indices in 1 s, seating each zero residual on the horizontal axis. [Remember]
Data: synthetic: eight samples x[n] = n + 4δ[n−4] for n = 0–7, with known ramp n and a four-unit impulse at n = 4.
Why here: Shows how subtracting a background differs from changing the event itself when the background is known.
Talk: In a real record, estimate the trend using a model and intervals that respect the event. | Check the raw and residual signals together. A poor estimate can subtract a real low-frequency component. | Use the residual for the depth and baseline comparisons.

## 213. `pitfalls-depth-definition` topic 5, definition, 1.5 min (ends at 304.5)
**Each Haar averaging level doubles the sample span.**
Text: Depth j gives blocks of 2ʲ samples in this Haar example. / Depths 1, 2 and 3 span 2, 4 and 8 samples.
Labels: Sample index / Level / Schematic
Remember: Check how much time each chosen level pools before using its approximation to time an event.
Screen: Stack eight teal sample dots above three initially empty Haar averaging rows with lengths four, two and one. Use orange dashed outlines for blocks and carry teal average nodes to their block centres. Moves: adjacent groups close toward their shared midpoint one row at a time.
Steps: On arrival draw dots across n = 0–7 with equal spacing. Move an orange bracket over indices 4 and 5 and repeat the same grouping over the rest. > Bring each pair to a common centre on row 1. Combine neighbouring two-sample blocks into four-sample blocks on row 2. [Text 1] > Close both four-sample brackets into one eight-sample bracket on row 3, placing span counts beside all three rows. [Text 2] [Remember]
Data: synthetic: eight equally spaced sample positions with a three-level decimated Haar averaging tree.
Why here: Only the averaging path is shown, to connect a deeper level with the time span it pools.
Talk: The split also produces detail coefficients at every level. | Haar has a simple block interpretation. Other wavelet filters can have longer effective supports. | Select depth using the event duration, useful bands, record length and boundary checks.

## 214. `pitfalls-depth-signal` topic 5, signal, 1.5 min (ends at 306)
**A deep approximation can hide the position of an impulse.**
Text: Averaging spreads the impulse across 2, 4, then 8 samples. / The full coefficient set still allows reconstruction.
Labels: Sample index / Amplitude / Schematic
Remember: Limit depth to useful levels and keep the detail needed to time a short event.
Screen: Stack the teal residual [0,0,0,0,4,0,0,0] over three aligned return rows for Haar approximations, all at indices 0–7 and amplitudes 0–4. Moves: hinged block braces extend across the affected block and reconstructed stems settle to its mean.
Steps: On arrival trace the residual from n = 0 to 7 and hold its four-unit impulse at n = 4. > At level 1 bring index 4 and 5 stems to 2 each. At level 2 sweep the brace over indices 4–7 and settle those stems at 1 each. > At level 3 expand the brace over indices 0–7 and settle all stems to 0.50. [Text 1] > Add the retained detail contributions back row by row to the deepest approximation, driving all stems back to the residual trace. [Text 2] [Remember]
Data: synthetic: eight samples x[n] = n + 4δ[n−4] for n = 0–7, with known ramp n and a four-unit impulse at n = 4.
Why here: Shows why approximation-only decisions can lose timing and distinguishes that choice from a lossless full decomposition.
Talk: The totals stay equal to 4 while peak height decreases as the same area spreads over more samples. | This is a check on what is retained or used, not a claim that decomposition by itself erases an event. | Keep a level or detail band appropriate for the event and compare it against a simple detector.

## 215. `pitfalls-baseline` topic 5, definition, 2 min (ends at 308)
**A baseline gives a fair reference for judging a new method.**
Text: A baseline is a reference method tested on the same records. / Gain = baseline error − new error. / 0.25 s − 0.10 s = 0.15 s lower error.
Labels: Reference method / New method / Error (s) / Schematic
Remember: Compare against a simple baseline using the same data, labels and metric.
Screen: Place one navy record strip above two lanes of an error ruler, 0–0.30 s. A square blue pointer and round teal pointer start at zero. Moves: route the identical input to each lane and advance each pointer to its scored error.
Steps: On arrival route the navy record from a common inlet to both lanes. [Text 1] > Move the blue square pointer to 0.25 s and the teal circle to 0.10 s along the same ruler. Bridge them with a black brace. [Text 2] > Carry both positions into the subtraction below the ruler and return 0.15 s to the brace. > Retract the result to the brace endpoints and freeze both source marks for a fair side-by-side read. [Text 3] [Remember]
Data: synthetic: illustrative timing errors 0.25 s and 0.10 s.
Why here: Provides a simple comparison rule and establishes that a baseline method and a background trend are different reference choices.
Talk: Hold the records, labels and score fixed across methods. | A sampling peak or a fixed-window method can be the baseline. | The example shows a possible comparison with invented scores. Use several records for the actual decision.

## 216. `pitfalls-baseline-replay` topic 5, method, 1.5 min (ends at 309.5)
**A simple detector is an essential comparison.**
Text: A fixed 3-unit limit on raw samples flags four points. / On residual samples it flags only the true event.
Labels: Sample index / Amplitude / 3-unit limit / Schematic
Remember: Keep a simple comparison on the same records and judge any wavelet gain against it.
Screen: Stack the navy raw record and teal residual on identical axes n = 0–7 and amplitude 0–8. Put a dotted height-3 limit on both and mark the true event at n = 4. Moves: one advancing cursor reads both records from n = 0 through 7 with a quarter-second dwell at each sample.
Steps: On arrival draw the raw and residual stems, then sweep the cursor across indices 0–3, reaching 3 but stopping short of a flag at equality. > Advance through indices 4–7 on the raw track and drop orange flags at all four crossings above 3. [Text 1] > Replay the cursor on the residual track, dropping one orange flag at index 4, then hold both counts beside the marked event. [Text 2] [Remember]
Data: synthetic: eight samples x[n] = n + 4δ[n−4] for n = 0–7, with known ramp n and a four-unit impulse at n = 4.
Why here: The comparison uses the same threshold and event label. It shows a reason to test a simple detrended detector before attributing a gain to wavelets.
Talk: This is a sample-by-sample limit, strictly above 3. It is not an event-grouping algorithm. | The ramp is known and subtraction is exact in this example. Real trend estimation can change the result. | Use the residual detector as the baseline for a wavelet detector with the same event labels. This toy example has no measured wavelet gain.

## 217. `applications-outline` topic 6, outline, 1 min (ends at 310.5)
**Applications in industry and AI**
Text: Wavelet features help find impacts, arcs and cracks in noisy records. / Every reported result has a test setting; check it before deploying.
Screen: House outline with blue panel and six full-opacity cards in roadmap order. Topic 6 shows a bearing beside a time-frequency map.
Steps: On arrival show the six topics and both approved lines beside the current bearing drawing.
Data: illustration
Why here: Connect the earlier methods to decisions about specific machines and recordings.
Talk: Start with a bearing. | Point to the map beside the machine. | Keep the study setting in mind as we move between applications.

## 218. `bearing-envelope-why` topic 6, why, 1 min (ends at 311.5)
**Why learn machinery fault detection? A bearing study tackled combined faults.**
Text: Zheng’s team proposed Legendre multiwavelets for bearing vibration. / The 2024 method paired them with envelope analysis. / Look for separate rhythms when faults occur together.
Labels: Schematic
Screen: Flat 2D. Blue bearing section at left, grey shaft, two analysis stations below. Moves: shaft turns clockwise once per 3 s at schematic speed.
Steps: On arrival the shaft turns inside the fixed race with the analysis path empty. > A blue vibration record strip feeds down to the first station in 2 s and stops. [Text 1] > The strip advances to the envelope station in 2 s as the shaft keeps turning. [Text 2] > Two orange brackets extend around the shared input in 1 s, leaving the output blank. [Text 3]
Data: E64
Why here: Combined faults motivate examining repetition in a single vibration record.
Talk: Follow the record through both operations. | The abstract describes a proposal. | How can a fast vibration carry a slower rhythm?

## 219. `bearing-envelope-analogy` topic 6, analogy, 1 min (ends at 312.5)
**A drummer can play fast rolls at a slow beat.**
Text: The sticks strike rapidly inside each roll. / The gap between rolls sets the beat.
Labels: Schematic
Remember: Measure the spacing between groups to find the slower rhythm.
Screen: Flat 2D. Side view of a blue drum, two grey sticks and a paper strip below. Moves: sticks alternate at four strikes per second during each half-second roll.
Steps: On arrival the sticks descend in alternation and the drum skin flexes at each contact. > Two contacts in 0.5 s press two orange marks onto the advancing strip, then the sticks lift. [Text 1] > Repeat at 1 s and 2 s, moving the strip left one roll spacing each second. Hold three pairs. [Text 2] [Remember]
Data: illustration
Why here: Stick strikes represent vibration cycles. Rolls represent groups of large cycles.
Talk: Listen for the roll spacing. | Point to the gaps. | A drummer chooses the rhythm. A bearing can carry several rhythms at once.

## 220. `bearing-envelope-definition` topic 6, definition, 1 min (ends at 313.5)
**An envelope traces the changing size of an oscillation.**
Text: Let T be the time between envelope peaks. / Repeat rate = 1/T = 1/0.5 s = 2 Hz.
Labels: Schematic / T / Time (s) / Amplitude
Remember: Envelope repetition can reveal impacts inside fast vibration.
Screen: Flat 2D. Blue oscillations with orange upper outline, time 0–1 s, amplitude −2 to 2. Moves: a dot traces 20 cycles per second of signal in 4 s. Use a 20 Hz cosine with envelope 1 − cos(4πt), t in seconds.
Steps: On arrival the blue dot runs to the first maximum at 0.25 s, leaving a growing outline. > Continue to 0.75 s and stretch a bracket between the two orange maxima over 2 s. [Text 1] > Carry 0.5 s into the reciprocal in 1 s and return 2 Hz to the bracket. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The Legendre-multiwavelet study (E64) reads compound faults from an envelope spectrum; students need the envelope idea before its bands make sense.
Talk: Trace the outer curve. | Use consecutive peaks of the outline. | Now compare two rates in one record.

## 221. `bearing-envelope-signal` topic 6, signal, 1 min (ends at 314.5)
**Two repeating impact patterns can share one bearing record.**
Text: One pattern repeats every 0.5 s. / The other repeats every 0.25 s.
Labels: Schematic
Remember: Compare 2 Hz and 4 Hz with expected fault rates before assigning causes.
Screen: Flat 2D. Two separated vibration bands with 40 and 80 Hz carriers and 10 ms bursts at multiples of 0.5 s and 0.25 s respectively. Time 0–1 s, height ±1. Moves: blue fronts traverse both bands in 4 s.
Steps: On arrival the two fronts draw the first bursts at zero, with orange outlines following the peaks. > Run to 0.5 s in 2 s and span the upper pair with a blue bracket. [Text 1] > Finish at 1 s in 2 s and step the lower bracket across four equal intervals. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Different bands can carry different repetition rates.
Talk: Count intervals, not peaks. | A harmonic could also explain the faster rate. | Next we need the time of a single event.

## 222. `plate-arrival-why` topic 6, why, 1 min (ends at 315.5)
**Why learn transient acoustic analysis? Plate waves had two modes.**
Text: A 2014 plate study compared arrival estimates. / Researchers timed two modes using wavelet minima and maxima. / The choice of peak affects the time you assign.
Labels: Schematic
Screen: Flat 2D. Blue plate in plan view above an empty time ruler. Moves: two outlined wavefronts expand from a central dot to the plate edges in 3 s at schematic speed.
Steps: On arrival a small pulse spreads from the centre with no source mechanism shown. > Two fronts reach the edge and stop as the empty ruler extends below in 2 s. [Text 1] > Two pointers labelled minimum and maximum approach the ruler from opposite sides in 1 s without fixing times. [Text 2] > Slide both pointers back to the two method names in 2 s without placing either at a measured time. [Text 3]
Data: E9
Why here: The study asks where to place an arrival marker on a short sound.
Talk: Follow the two forms of motion. | No winning rule is given here. | Which part of a passing pulse would you time?

## 223. `plate-arrival-analogy` topic 6, analogy, 1 min (ends at 316.5)
**A passing flag reaches its tip before its tail.**
Text: A runner passes a post carrying a long flag. / The post marks different times for the pole and tail.
Labels: Schematic
Remember: An arrival rule must specify which part of the event to time.
Screen: Flat 2D. Side view of blue runner moving right, grey post and trailing orange flag. Moves: runner crosses the scene in 4 s at constant pace.
Steps: On arrival the runner approaches the post from the left, flag trailing horizontally behind. > The pole reaches the post after 2 s and trips the upper clock, which holds its reading. [Text 1] > The tail clears the post 1 s later and trips the lower clock. Freeze the two readings. [Text 2] [Remember]
Data: illustration
Why here: Flag length represents pulse duration. The post represents a sensor and the clocks mark alternative features.
Talk: Watch the post. | Both clocks see the same passage. | A flag has a sharp edge. A wave may fade gradually into noise.

## 224. `plate-arrival-definition` topic 6, definition, 1 min (ends at 317.5)
**Arrival time marks a chosen point on a passing wave.**
Text: At sample n, time t = nΔt for sample spacing Δt. / t = 3 × 2 ms = 6 ms.
Labels: Schematic / Sample n / Coefficient
Remember: State the timing rule and sample spacing when reporting an arrival.
Screen: Flat 2D. Blue coefficient stems at 0, 2, 4, 6, 8 ms with heights 0, 1, 2, 4, −3. Moves: orange cursor scans right in 2 s.
Steps: On arrival the cursor begins at sample zero and raises each blue stem in turn. > At sample three the tallest stem locks a ring at its tip as the cursor continues to sample four. [Text 1] > Move 3 and 2 ms into the product in 1 s, then pin 6 ms below the tallest stem. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The plate study (E9) compares arrival-time estimates; students need the idea of a chosen arrival point before the comparison.
Talk: Use the positive maximum here. | The negative minimum occurs later. | Compare both rules on the same sound.

## 225. `plate-arrival-signal` topic 6, signal, 1 min (ends at 318.5)
**Two rules can time the same plate pulse differently.**
Text: At one scale the positive maximum occurs at 6 ms. / The negative minimum follows at 8 ms.
Labels: Schematic
Remember: A 2 ms difference between rules does not establish which is closer to the true arrival.
Screen: Flat 2D. Time 0–10 ms, coefficient −4 to 4. Blue stems every 2 ms with values 0, 1, 2, 4, −3, 0. Moves: cursor advances 2 ms per second.
Steps: On arrival the cursor grows the first three stems from zero and tracks the current maximum. > At 6 ms the fourth stem lifts the orange maximum marker to 4 and locks its time. [Text 1] > Continue to 10 ms and drop the minimum marker to −3 at 8 ms. Hold both times. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Students can distinguish rule disagreement from timing error.
Talk: Read the two times. | A known reference would let us measure error. | Now follow a motor current instead of sound.

## 226. `joint-current-why` topic 6, why, 1 min (ends at 319.5)
**Why learn robot motor monitoring? A joint test varied servo settings.**
Text: Researchers split joint current into bands using empirical wavelets. / The 2025 test used one standard and 24 abnormal settings. / Detection accuracy exceeded 90%. Compare current under matched loads.
Labels: Schematic
Screen: Flat 2D. Blue robot elbow with grey motor, lower strip of setting marks. Moves: forearm pivots back and forth over a schematic 3 s cycle.
Steps: On arrival the arm pivots about its fixed elbow and a blue lead runs to the current input. > A strip of paper runs from the current input through a band splitter in 2 s. [Text 1] > A counter advances from one standard mark to 24 separate abnormal marks in 3 s. [Text 2] > An orange gauge sweeps past 90% in 2 s and stops at an open arrow without an exact endpoint. [Text 3]
Data: E52
Why here: Motor current supplies a way to check servo behaviour across settings.
Talk: Watch the joint lead. | Settings differ from individual recordings. | What else could change the current?

## 227. `joint-current-analogy` topic 6, analogy, 1 min (ends at 320.5)
**A cyclist pushes harder when the hill gets steeper.**
Text: Pedal force rises on the slope. / Compare riders on the same slope.
Labels: Schematic
Remember: Match the working load before comparing motor currents.
Screen: Flat 2D. Blue cyclist on a level path that rises to the right, grey pedal spring and orange load pointer. Moves: wheels roll with the path in 4 s.
Steps: On arrival the rider pedals along the flat and the spring compresses slightly with each push. > As the wheels climb the slope the spring compresses further and drives the pointer upward over 2 s. [Text 1] > A second rider follows the same uphill path in 2 s and the two peak marks coincide. [Text 2] [Remember]
Data: illustration
Why here: Slope represents load. Pedal force stands for current and the riders represent repeated runs.
Talk: Look at the spring. | The hill alone changes effort. | A motor controller can also change current independently of load.

## 228. `joint-current-definition` topic 6, definition, 1 min (ends at 321.5)
**Joint current change measures a departure from a reference run.**
Text: Change = running current − reference current. / 3 A − 2 A = 1 A.
Labels: Schematic
Remember: Compare the same motion, load and frequency band across runs.
Screen: Flat 2D. Two blue current bars against a 0–4 A scale. Moves: a grey joint turns through the same arc twice in 2 s per run.
Steps: On arrival the reference run lifts its bar to 2 A as the elbow bends to the right. > Repeat the bend and lift the new bar to 3 A beside the reference over 2 s. [Text 1] > Move both heights into the subtraction in 1 s and fit the orange 1 A bracket above 2 A. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The robot study (E52) detects injected servo faults; the departure from a normal reference run is the quantity students should read.
Talk: Hold the motion constant. | Use current magnitude within one band. | Look for a change that persists.

## 229. `joint-current-signal` topic 6, signal, 1 min (ends at 322.5)
**A current band can change during a repeated robot move.**
Text: Both runs start at 2 A. / Only the second rises to 3 A during the turn.
Labels: Schematic
Remember: Check repeated departures against matched reference runs before flagging a joint.
Screen: Flat 2D. Two band magnitude traces, time 0–3 s, current 0–4 A. Moves: blue circle and grey square advance together at one second per second.
Steps: On arrival both traces grow from zero time to 1 s at 2 A, with the square behind the circle. > At 1 s the circle rises to 3 A while the square stays at 2 A until 2 s. [Text 1] > Both fronts return to 2 A at 2 s and finish at 3 s. Hold the orange gap over the turn. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Time localisation identifies the part of the motion worth inspecting.
Talk: Follow the circle. | A different payload could explain the gap. | Next we check errors on recordings from people.

## 230. `heart-errors-why` topic 6, why, 1 min (ends at 323.5)
**Why learn biomedical signal analysis? Heart-sound labels disagreed.**
Text: A 2026 wavelet classifier tested PhysioNet 2016 heart sounds. / At its chosen threshold, 48 of 486 test recordings were misclassified. / Check which sounds the model misses before considering clinical use.
Labels: Schematic
Screen: Flat 2D. Blue recording reel above a grey test counter and orange error counter. Moves: tape runs right at a schematic 162 recordings per second.
Steps: On arrival the reel turns clockwise and feeds the database strip toward the classifier. > The strip passes the reader in 3 s as its counter reaches 486, then the reel stops. [Text 1] > A summary dial sweeps from zero to 48 errors in 1 s beside the fixed total. [Text 2] > A magnifying lens moves from the total to the error dial in 1 s and holds without assigning error types. [Text 3]
Data: E65
Why here: Patient recordings require careful interpretation of classification errors.
Talk: Count recordings rather than patients. | The total combines error types. | How many errors were missed abnormalities?

## 231. `heart-errors-analogy` topic 6, analogy, 1 min (ends at 324.5)
**A sorter can send a letter to the wrong town.**
Text: Each envelope carries an address. / A wrong chute creates a sorting error.
Labels: Schematic
Remember: Count mismatches between assigned and reference labels.
Screen: Flat 2D. Blue envelopes stamped with circles or squares slide down a grey ramp into matching chutes. Moves: gravity drives each envelope down in 1 s.
Steps: On arrival a circle envelope slides toward the fork as the gate swings toward the circle chute. > The first envelope reaches the circle tray and a square envelope enters the ramp from above. [Text 1] > The gate stays fixed and the square slides into the circle tray. Hold the mismatched shapes. [Text 2] [Remember]
Data: illustration
Why here: Addresses represent reference labels. Chutes represent model decisions.
Talk: Follow the square. | The two labels disagree. | An address is usually clear. Heart sounds can be ambiguous.

## 232. `heart-errors-definition` topic 6, definition, 1 min (ends at 325.5)
**Classification error rate is the fraction of incorrect labels.**
Text: Error rate = wrong labels / total labels. / 1/4 = 25%.
Labels: Schematic
Remember: An overall error rate hides which type of mistake occurred.
Screen: Flat 2D. Four blue recording strips with reference and predicted shapes underneath. Moves: grey reader travels left to right across four pairs in 2 s. The first three pairs match. The last reference square is paired with a circle.
Steps: On arrival the reader crosses the first matching circles and advances the total counter to one. > Scan the remaining three pairs, raising the total to four and the mismatch count to one at the final square. [Text 1] > Carry the counts into the fraction in 1 s and shade one quarter of the orange error bar. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The heart-sound study (E65) reports 48 misclassified recordings out of 486; students need the error-rate idea to read that number.
Talk: Count disagreements. | Use all recordings in the denominator. | Next inspect the sound that was missed.

## 233. `heart-errors-signal` topic 6, signal, 1 min (ends at 326.5)
**A short sound can fall below a chosen cutoff.**
Text: Two heart sounds reach 0.8 and 0.3 units. / A cutoff of 0.5 misses the weaker sound.
Labels: Schematic
Remember: A missed sound alone cannot establish a medical diagnosis.
Screen: Flat 2D. Blue wavelet magnitudes in a chosen band, 0–1 unit over 0–1 s. Triangular pulses centred at 0.2 and 0.6 s, width 0.2 s. Moves: dot advances 0.25 s per second.
Steps: On arrival the dot rises from zero to 0.8 and falls as it traces the first pulse. > Continue through the 0.3 peak to 1 s and lock both peak markers. [Text 1] > Lift the grey cutoff from zero to 0.5 in 1 s, leaving the second marker beneath it. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Show how a time-local feature can disappear from a decision.
Talk: Read the two peaks. | This is a teaching rule, separate from the study classifier. | Which numbers can a model take from a map?

## 234. `map-features-why` topic 6, why, 1 min (ends at 327.5)
**Why learn time-frequency inputs for AI? Two models used map features.**
Text: A 2026 CWRU bearing study ranked eight CWT scalogram features. / Both classifiers reached 98.3% accuracy in tenfold cross-validation. / Test whether map features transfer to another machine.
Labels: Schematic
Screen: Flat 2D. Blue map grid without values above eight feature slots and two grey model inputs. Moves: a reader sweeps across the grid in 2 s.
Steps: On arrival the reader crosses the empty grid with model inputs closed below. > Eight feature tokens detach from the grid edge and settle into ranked slots over 2 s. [Text 1] > Copies feed both models in 2 s and both accuracy bars extend to 98.3% on a 0–100% scale. [Text 2] > A grey measuring rule slides from the bars back to the CWRU grid in 1 s and stops at its edge. [Text 3]
Data: E5
Why here: The result concerns ranked inputs from a particular dataset.
Talk: Follow the eight tokens. | Both models used the same dataset. | What does one feature preserve?

## 235. `map-features-analogy` topic 6, analogy, 1 min (ends at 328.5)
**A camera crop can keep a bird and lose its nest.**
Text: A wide view includes both objects. / A narrow view keeps only the bird.
Labels: Schematic
Remember: A selected region preserves only part of the original picture.
Screen: Flat 2D. Blue bird perched on a branch with a grey nest to its right. Moves: square camera frame narrows around the bird over 2 s.
Steps: On arrival the camera pans from the nest to the bird with both inside its wide frame. > The frame widens to the edges of the branch and the bird hops toward the nest. [Text 1] > The lens zooms onto the bird for 2 s until the nest passes beyond the right edge. [Text 2] [Remember]
Data: illustration
Why here: The crop represents feature selection. The bird and nest represent separate regions of a map.
Talk: Think of a wavelet as a camera lens. | Follow the nest as the view narrows. | A numerical feature can also lose detail inside the crop.

## 236. `map-features-definition` topic 6, definition, 1 min (ends at 329.5)
**A map feature summarises a selected part of a scalogram.**
Text: Mean power = sum of cell powers / cell count. / (2 + 4)/2 = 3 units.
Labels: Schematic
Remember: Choose the time and scale region before calculating a model input.
Screen: Flat 2D. Two blue cells at one scale with powers 2 and 4. Moves: a reader crosses both cells from left to right in 2 s.
Steps: On arrival the reader fills the first cell to two units and begins the second cell. > The second fills to four and copies of both heights stack into a six-unit column. [Text 1] > Move the values into the fraction and split the column into equal heights of three over 2 s. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The bearing study (E5) classifies from eight ranked scalogram features; students need to know what one such feature summarises.
Talk: Read the powers rather than colours alone. | This example uses a mean. | Now swap the times of the two peaks.

## 237. `map-features-signal` topic 6, signal, 1 min (ends at 330.5)
**A mean can hide the order of two bursts.**
Text: One band reads 2 then 4 units. / The reverse order gives the same mean of 3.
Labels: Schematic
Remember: Keep separate time regions when event order matters to the classifier.
Screen: Flat 2D. Two blue two-cell rows, time 0–2 s, one scale, powers 2 and 4. Moves: a vertical scanner travels right at one cell per second.
Steps: On arrival the scanner fills the upper row in order, first pale 2 then dark 4. > Run the scanner again across the lower row, filling dark 4 then pale 2 over 2 s. [Text 1] > Move both pairs into separate averaging bars over 2 s. Both stop at 3 on a 0–4 scale. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Identical features can represent distinct events.
Talk: Read the rows left to right. | A classifier receiving only the mean loses order. | Next look for a weak impact.

## 238. `weak-impact-why` topic 6, why, 1 min (ends at 331.5)
**Why learn early bearing impacts? A team sought weak fault signals.**
Text: Feng’s team studied early rolling-bearing faults in 2024. / They combined stochastic resonance, harmonic wavelet packets and a probability density model. / Look for weak impacts before planning maintenance.
Labels: Schematic
Screen: Flat 2D. Blue bearing section at left with grey analysis route winding below. Moves: the inner ring turns clockwise once per 3 s at schematic speed.
Steps: On arrival the ring rotates inside the stationary outer race while the route remains empty. > A vibration strip feeds from the housing to the start of the route over 2 s. [Text 1] > The strip passes three named processing stations over 3 s and stops before any result. [Text 2] > A lens travels along the strip back to the bearing in 2 s and centres on the rolling elements. [Text 3]
Data: E67
Why here: Early maintenance decisions depend on finding weak impact evidence.
Talk: Follow the proposed processing chain. | The case studies give no maintenance deadline here. | How can we recover a faint rhythm?

## 239. `weak-impact-analogy` topic 6, analogy, 1 min (ends at 332.5)
**Regular taps can stand out among irregular knocks.**
Text: A blue hammer taps at equal intervals. / Grey knocks fill the gaps.
Labels: Schematic
Remember: Repeated timing can help reveal weak impacts in noise.
Screen: Flat 2D. Two hammers above a moving paper roll, blue left and grey right. Moves: the roll feeds left at one division per second.
Steps: On arrival the blue hammer strikes the roll at zero and lifts, leaving a small round mark. > The blue hammer repeats at 2 and 4 s, each contact pressing a mark into the moving paper. [Text 1] > Replay with the grey hammer striking larger square marks at 1 and 3.5 s. Hold the full strip. [Text 2] [Remember]
Data: illustration
Why here: Round marks represent impacts. Square marks represent unrelated disturbances.
Talk: Track the spacing. | The largest mark can come from a disturbance. | Real recordings give us no shapes identifying the source.

## 240. `weak-impact-definition` topic 6, definition, 1 min (ends at 333.5)
**Impact spacing measures the time between successive impacts.**
Text: Spacing = later time − earlier time. / 40 ms − 20 ms = 20 ms.
Labels: Schematic
Remember: Repeated spacing supports a rhythmic source even when impact heights vary.
Screen: Flat 2D. Blue vibration spikes at 20 and 40 ms on a 0–60 ms axis, height 1 unit. Moves: a dot runs right at 20 ms per second.
Steps: On arrival the trace grows to the first sharp pulse and an orange pin locks at 20 ms. > The dot draws the second spike at 40 ms and extends a bracket from the first pin. [Text 1] > Carry the times into the subtraction in 1 s and place 20 ms over the bracket. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The bearing case (E67) describes weak repeated impacts; the spacing between impacts is the quantity that exposes a periodic fault.
Talk: Use the same point on each pulse. | One interval alone gives little evidence. | Compare a noisy record with a selected band.

## 241. `weak-impact-before-after` topic 6, before_after, 1 min (ends at 334.5)
**A selected band can expose a weak impact train.**
Text: Large disturbances dominate the full record. / The impact band repeats every 20 ms.
Labels: Schematic
Remember: Check whether the same spacing survives across records before scheduling an inspection.
Screen: Flat 2D. Time 0–60 ms, amplitude ±4 units. Sum three short 1-unit exponentially damped (2 ms decay time) 1 kHz bursts at 10, 30, 50 ms and a 3-unit 50 Hz sine. Moves: fronts run at 20 ms per second.
Steps: On arrival the upper blue trace grows to 30 ms with the slow wave dominating the shorter bursts. > Finish the full trace at 60 ms in 1.5 s and hold its larger swings. [Text 1] > Replay the known burst component alone below in 3 s. Span the first two starts with an orange bracket. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: An ideal separation illustrates why a useful band matters.
Talk: Follow the short bursts. | The lower trace uses the known synthetic component. | A real filter may leave noise or remove part of the impact.

## 242. `gear-tracking-why` topic 6, why, 1 min (ends at 335.5)
**Why learn gearbox tracking? Shaft speed varied during the test.**
Text: A 2024 wavelet study compared healthy and cracked gears. / Shaft frequency ranged from 8 to 25 Hz. / The method showed fault sidebands. Track them relative to shaft speed.
Labels: Schematic
Screen: Flat 2D. Blue gear pair above a grey shaft frequency ruler from 8 to 25 Hz. Moves: gears mesh in opposite directions at schematic speed.
Steps: On arrival the gears turn in contact while the ruler remains empty. > A sectional outline of the cracked gear moves beside the healthy outline in 2 s for comparison. [Text 1] > Brackets extend from the ruler centre to 8 and 25 Hz over 2 s without showing a speed history. [Text 2] > Trace the two sides of the mesh marker with orange pointers in 1 s without assigning frequencies. [Text 3]
Data: E55
Why here: Moving sidebands need a speed reference to interpret them.
Talk: Point to the shaft range. | The endpoints give no speed history. | What follows a changing rotation rate?

## 243. `gear-tracking-analogy` topic 6, analogy, 1 min (ends at 336.5)
**A moving ladder carries its rungs together.**
Text: A lift raises a ladder past a fixed mark. / The middle rung moves away from the mark.
Labels: Schematic
Remember: Follow the moving centre when looking for nearby peaks.
Screen: Flat 2D. Blue ladder on a grey lift beside an orange wall tick. Moves: lift travels upward one rung spacing per second.
Steps: On arrival the lift starts with the middle rung level with the orange tick and two neighbouring rungs visible. > The lift rises one spacing in 1 s and the lower rung passes the tick. [Text 1] > Raise it another spacing and slide a bracket with the middle rung, holding the neighbour distance fixed. [Text 2] [Remember]
Data: illustration
Why here: Rungs represent peaks. The wall tick represents a fixed frequency and lift height represents the moving centre.
Talk: Watch the middle rung. | The fixed mark changes its meaning. | Real gear sideband spacing can change as speed changes.

## 244. `gear-tracking-definition` topic 6, definition, 1 min (ends at 337.5)
**Gear sidebands are peaks beside the gear mesh frequency.**
Text: Mesh frequency = teeth × shaft rate. / 10 × 2 Hz = 20 Hz.
Labels: Schematic / 4× slower / Frequency (Hz)
Remember: One shaft cycle can produce many tooth contacts.
Screen: Flat 2D. Blue ten-tooth wheel with a grey contact point, lower frequency ruler 0–30 Hz. Moves: wheel turns clockwise once in 2 s, fourfold slowdown.
Steps: On arrival the wheel advances to the contact point and the first tooth trips a counter. > Complete the revolution and count ten contacts while the shaft gauge reads 2 Hz. [Text 1] > Carry both values into the product and raise the 20 Hz line with neighbours at 18 and 22 Hz. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The gearbox study (E55) reports sidebands that change with shaft speed; students need the idea of a sideband before reading that result.
Talk: Count teeth at the contact. | The example uses one shaft cycle per modulation cycle. | Follow the neighbours as speed rises.

## 245. `gear-tracking-signal` topic 6, signal, 1 min (ends at 338.5)
**Gear peaks move apart as the shaft speeds up.**
Text: At 2 Hz the peaks sit at 18, 20 and 22 Hz. / At 3 Hz they reach 27, 30 and 33 Hz.
Labels: Schematic
Remember: Compare peak spacing with shaft rate before attributing a sideband to damage.
Screen: Flat 2D. Time 0–2 s, frequency 0–40 Hz. Blue mesh track and dashed neighbours at 9, 10 and 11 times shaft rate. Moves: cursor advances 0.5 s per second.
Steps: On arrival the cursor starts at zero with the three tracks growing from the left edge. > Draw the first second at constant 2 Hz and hold the three initial heights. [Text 1] > Raise the rate linearly to 3 Hz over the next second, drawing all three slopes in 2 s. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Tracking shows why a fixed band can lose a peak.
Talk: Follow the dashed tracks. | Spacing grows from two to three hertz. | A sideband alone cannot identify a crack.

## 246. `solar-arc-why` topic 6, why, 1 min (ends at 339.5)
**Why learn solar DC arc detection? Two test arcs passed as normal.**
Text: A 2026 photovoltaic series-arc classifier reached 99.89% test accuracy. / The model labelled two 200 V, 7 A arc samples normal. / Inspect missed arcs when evaluating fire prevention.
Labels: Schematic
Screen: Flat 2D. Blue solar panel connected to a grey test bench, with two sample strips below. Moves: a test summary pointer sweeps across a 0–100% dial in 2 s.
Steps: On arrival the bench dial begins at zero and a blue line follows the cable to the test reader. > The pointer reaches 99.89% and holds while the reader stops at the test summary. [Text 1] > Two orange arc sample strips slide into the normal tray over 2 s, both bearing the test conditions. [Text 2] > A lens moves from the dial to the two strips and enlarges their mismatched labels over 1 s. [Text 3]
Data: E1
Why here: The missed arcs show why the cost of an error matters in this setting.
Talk: Read the voltage and current. | These are test samples. | What does accuracy hide?

## 247. `solar-arc-analogy` topic 6, analogy, 1 min (ends at 340.5)
**A net can catch most leaves and let a twig through.**
Text: A stream carries leaves toward a net. / A thin twig passes through a gap.
Labels: Schematic
Remember: Check which dangerous events escape the detection rule.
Screen: Flat 2D. Overhead view of a blue stream with a grey net across its right end. Moves: leaves and a narrow orange twig travel right in 3 s.
Steps: On arrival the stream carries broad leaves and a narrow twig toward the net from the left. > Leaves reach the mesh and stop while the twig turns parallel to the flow. [Text 1] > The twig passes between two strands in 1 s and drifts right beyond the trapped leaves. [Text 2] [Remember]
Data: illustration
Why here: The net represents a decision rule. The twig represents an arc and leaves represent other samples.
Talk: Follow the twig. | The net catches many objects. | A classifier uses signal features rather than physical size.

## 248. `solar-arc-definition` topic 6, definition, 1 min (ends at 341.5)
**Missed arc rate counts the fraction of true arcs labelled normal.**
Text: Missed arc rate = missed arcs / all true arcs. / 1/5 = 20%.
Labels: Schematic
Remember: Use actual arcs as the denominator when assessing missed hazards.
Screen: Flat 2D. Five blue arc records on a belt, one with a normal label. Moves: belt advances one record per half second under a grey reader.
Steps: On arrival the first arc passes the reader and the true-arc counter advances to one. > Scan the rest in 2 s, stopping at five true arcs and one orange mismatch. [Text 1] > Carry one and five into the fraction and fill one fifth of the error gauge over 1 s. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The PV study (E1) reports arc samples misclassified as normal; students need the term missed arc to read that result.
Talk: Count all true arcs. | A high accuracy can coexist with misses. | Now inspect a short current disturbance.

## 249. `solar-arc-signal` topic 6, signal, 1 min (ends at 342.5)
**A brief current change can escape a detection rule.**
Text: A short band burst reaches 0.4 A. / The rule flags peaks above 0.5 A.
Labels: Schematic
Remember: Test weak arcs separately before relying on an alarm for fire prevention.
Screen: Flat 2D. Band magnitude 0–1 A over 0–10 ms, triangular pulse from 4 to 6 ms peaking at 5 ms. Moves: cursor runs right at 2 ms per second.
Steps: On arrival the blue trace advances to 4 ms along zero while the reader waits above it. > Draw the pulse to 6 ms and lock the orange 0.4 A marker at its apex. [Text 1] > Extend the 0.5 A line across the plot and run to 10 ms with the flag down. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: An explicit rule explains how a disturbance can be missed.
Talk: Read the peak against the line. | This simple rule illustrates a miss, independent of the study model. | Now look for a slow offset.

## 250. `solar-arc-limits` topic 6, limits, 1 min (ends at 343.5)
**Lowering the cutoff can also flag normal operation.**
Text: A normal switching burst reaches 0.4 A. / At 0.3 A both bursts trigger the rule.
Labels: Schematic / Arc / Switch
Remember: Evaluate missed arcs and false alarms together on labelled records.
Screen: Flat 2D. Two labelled band peaks at 0.4 A, one arc and one switch, on a 0–1 A scale. Moves: cutoff drops from 0.5 to 0.3 A in 2 s. The two peaks belong to separate records.
Steps: On arrival two blue bars rise to 0.4 A while the grey cutoff holds at 0.5 A. > The normal switch marker travels from the lower axis to the second peak and locks there. [Text 1] > Drop the cutoff through both heights. Two orange flags rise together and hold at 0.3 A. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Equal peak heights expose a limitation of the single-feature rule.
Talk: Compare the equal heights. | The switch also triggers the alarm. | Look for an additional feature.

## 251. `transformer-offset-analogy` topic 6, analogy, 1 min (ends at 344.5)
**A floating marker can bob around a rising waterline.**
Text: Small waves lift and lower the marker. / Filling the tank raises its average height.
Labels: Schematic
Remember: Track the centre of an oscillation to see a changing offset.
Screen: Flat 2D. Side view of a pale tank with blue water and an orange float. Moves: float bobs once per second as the waterline rises.
Steps: On arrival the float follows a ripple above and below the initial grey mark for 1 s. > A side inlet opens and water enters from the left as the float keeps bobbing. [Text 1] > The mean waterline rises one division in 2 s, then the inlet closes and the float continues. [Text 2] [Remember]
Data: illustration
Why here: Waterline represents current baseline. Ripples represent alternating current.
Talk: Watch the centre of the motion. | The ripple height stays constant. | Water has a floor. Current can cross zero.

## 252. `transformer-offset-definition` topic 6, definition, 1 min (ends at 345.5)
**DC bias shifts the average current away from zero.**
Text: Cycle mean = sum of samples / sample count. / (−1 + 3)/2 = 1 A.
Labels: Schematic
Remember: Use complete cycles and check sensor offset before interpreting DC bias.
Screen: Flat 2D. Two blue samples at opposite peaks of a cycle on a −3 to 3 A ruler. Moves: a cursor crosses one cycle in 2 s.
Steps: On arrival the cursor reaches the negative peak and drops a point to −1 A below zero. > Continue to the opposite peak and lift a second point to 3 A above zero. [Text 1] > Carry both values into the mean and move the orange centre line from zero to 1 A. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: Item 11.9.9 has no verified case yet (see no_source); this slide only defines the term.
Talk: These two samples are opposite phases of a sinusoid. | The average cancels the alternating part. | Now repeat the estimate over time.

## 253. `transformer-offset-signal` topic 6, signal, 1 min (ends at 346.5)
**Transformer current can develop a changing DC bias.**
Text: The first two cycles average 0 A. / The next two average 1 A.
Labels: Schematic
Remember: Compare cycle means across time to locate a change in transformer bias.
Screen: Flat 2D. Four cycles of a 2 A sine over 0–80 ms, offset jumps from zero to 1 A at 40 ms. Axis −3 to 3 A. Moves: dot travels 20 ms per second.
Steps: On arrival the blue trace draws one cycle with a grey zero line through the centre. > Complete the second cycle at 40 ms and draw its mean at zero below the trace. [Text 1] > Run the final cycles to 80 ms and lift the orange mean to 1 A at the boundary. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: A whole-record mean would hide the time of the shift.
Talk: Follow the centre line. | The full mean is half an ampere. | A slow wavelet approximation can follow the baseline.

## 254. `crack-onset-why` topic 6, why, 1 min (ends at 347.5)
**Why learn acoustic crack timing? Cleaning shifted the onset.**
Text: A 2014 concrete-prism experiment timed acoustic emission. / Onset moved from 233 ms in noise to 250 ms after wavelet denoising. / Check each sensor’s onset before locating a crack.
Labels: Schematic
Screen: Flat 2D. Grey prism above a blue time ruler from 200 to 270 ms with an orange marker. Moves: a cursor scans the ruler at 20 ms per second.
Steps: On arrival the cursor starts at 200 ms below the prism and moves toward the first estimate. > The cursor reaches 233 ms and leaves a blue pin at the noisy estimate. [Text 1] > On replay the cursor travels from 200 to 250 ms and leaves an orange pin at the cleaned estimate. [Text 2] > Extend a bracket between the pins in 1 s while keeping the prism still. [Text 3]
Data: E56
Why here: A changed pick affects the timing input to localisation.
Talk: Compare the two estimates. | Neither establishes the true onset by itself. | What if both sensors shift equally?

## 255. `crack-onset-analogy` topic 6, analogy, 1 min (ends at 348.5)
**Two runners can start late and finish just as far apart.**
Text: Two runners cross a finish line one second apart. / A late start shifts both times equally.
Labels: Schematic
Remember: Location estimates based on arrival differences depend on unequal timing shifts.
Screen: Flat 2D. Two blue runners on parallel tracks with a common grey finish line and clock. Moves: runners travel right for 2 and 3 s.
Steps: On arrival the runners leave the left line together and the clock starts at zero. > Their noses pass the finish at 2 and 3 s, freezing two clock hands one second apart. [Text 1] > Replay with a one-second wait. Both hands stop at 3 and 4 s with the same gap. [Text 2] [Remember]
Data: illustration
Why here: Runners represent waves reaching two sensors. The clock gap represents the arrival difference.
Talk: Track the gap. | Both readings changed. | Actual signal cleaning can shift the two picks by different amounts.

## 256. `crack-onset-definition` topic 6, definition, 1 min (ends at 349.5)
**Arrival difference compares two sensor times for one event.**
Text: Delay = time at B − time at A. / 7 ms − 5 ms = 2 ms.
Labels: Schematic / A / B
Remember: A positive delay here means sensor A received the sound first.
Screen: Flat 2D. Blue bar with sensors A and B at opposite ends and a pulse source nearer A. Moves: fronts spread from the source at equal speed.
Steps: On arrival two fronts travel outward from the source as the common clock advances from zero. > The left front reaches A at 5 ms and the right reaches B at 7 ms over 2 s. [Text 1] > Move both clock readings into the subtraction and return 2 ms to the gap between markers. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The concrete-prism study (E56) compares emission onsets before and after denoising; students need the arrival difference to follow that comparison.
Talk: Keep the sensor order fixed. | Both clocks need a common time base. | Check the same procedure on another structure.

## 257. `crack-onset-before-after` topic 6, before_after, 1 min (ends at 350.5)
**A timing shift at one sensor changes the arrival difference.**
Text: On a beam, A and B mark 5 and 7 ms. / Moving only A to 6 ms halves the delay.
Labels: Schematic / A / B
Remember: Recheck wave speed and onset rules for each structure before estimating crack location.
Screen: Flat 2D. Two acoustic traces over 0–10 ms, amplitude 0–1. A has a 0.2 precursor at 5 ms and unit pulse at 6 ms. B has a unit pulse at 7 ms. Moves: cursor advances 2 ms per second.
Steps: On arrival the cursor runs to 5 ms and pins the first small pulse on the upper trace. > Continue to 10 ms and span the first arrivals at 5 and 7 ms with a blue bracket. [Text 1] > Remove the precursor on replay and move A to 6 ms. Shrink the bracket from 2 to 1 ms. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Changing one arrival shows how cleaning can change a location input.
Talk: Compare the two spans. | The precursor could be real. | Different materials can carry sound at different speeds.

## 258. `wireless-bands-analogy` topic 6, analogy, 1 min (ends at 351.5)
**A forked stream can split again on both sides.**
Text: Water divides into two channels. / Each channel divides again.
Labels: Schematic
Remember: Splitting both branches gives finer choices for isolating interference.
Screen: Flat 2D. Blue stream runs downhill between grey banks into two forks and then four outlets. Moves: water fronts travel downward one branch per second.
Steps: On arrival the water runs from the top inlet to the first fork and splits around a stone. > The two fronts reach separate stones and split again into four streams over 1 s. [Text 1] > An orange leaf follows the outer right channel while the remaining outlets keep flowing. [Text 2] [Remember]
Data: illustration
Why here: Channels represent frequency bands. The leaf represents unwanted content concentrated in one band.
Talk: Follow both forks. | Each branch splits again. | An impulse can spread across many bands, unlike the leaf.

## 259. `wireless-bands-definition` topic 6, definition, 1 min (ends at 352.5)
**A wavelet packet splits both low and high frequency branches.**
Text: Band width = total width / band count. / 800 Hz / 4 = 200 Hz.
Labels: Schematic
Remember: Equal ideal bands illustrate how packet splitting narrows the frequency range.
Screen: Flat 2D. Blue frequency strip from 0 to 800 Hz over a two-level tree. Moves: grey dividers descend through the branches in 2 s.
Steps: On arrival the centre divider cuts the strip at 400 Hz and the halves descend to separate branches. > Split both halves at 200 and 600 Hz and lower all four strips to the leaves. [Text 1] > Carry 800 Hz and four into the fraction and return 200 Hz to the rightmost strip. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: Item 11.9.11 has no verified case yet (see no_source); this slide only defines the term.
Talk: Follow the high branch too. | Real filter boundaries overlap. | Now test a short disturbance.

## 260. `wireless-bands-signal` topic 6, signal, 1 min (ends at 353.5)
**A wireless impulse can disturb every packet band.**
Text: Four bands jump at 5 ms. / Suppressing one band leaves three jumps.
Labels: Schematic
Remember: Check all bands and protect the wanted radio signal before suppressing a burst.
Screen: Flat 2D. Four blue packet magnitude rows over 0–10 ms, range 0–2 units. Equal 2-unit spikes at 5 ms. Moves: cursor sweeps at 2 ms per second.
Steps: On arrival the cursor moves left to right through the quiet baseline of all four rows. > At 5 ms four orange spikes rise together as the cursor passes, then the traces return to zero. [Text 1] > Mute the highest band over 1 s and replay all rows. Three spikes remain at the same time. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: A broadband disturbance defeats a single-band remedy.
Talk: Count the surviving spikes. | A packet filter may spread an impulse in time. | Next let training adjust a filter.

## 261. `adaptive-filter-why` topic 6, why, 1 min (ends at 354.5)
**Why learn trainable wavelet layers? A bearing model adapted its filters.**
Text: A 2026 bearing study used a discrete wavelet transform. / Training adjusted the filters that split vibration into bands. / Check what the learned bands preserve for fault detection.
Labels: Schematic
Screen: Flat 2D. Blue vibration strip above a grey pair of filter outlines, with a return path from training. Moves: strip feeds right through the pair in 2 s.
Steps: On arrival the strip advances from the left toward the transform input with the return path empty. > The strip feeds through the two branches in 2 s, leaving both outputs unscaled. [Text 1] > An orange training marker travels back to the filter pair in 2 s and turns both adjustment knobs. [Text 2] > A second pass travels through the adjusted pair in 2 s without plotting any claimed response. [Text 3]
Data: E66
Why here: Training can alter the decomposition itself.
Talk: Follow the return path. | The abstract specifies trainable filters. | How does changing a weight affect a response?

## 262. `adaptive-filter-analogy` topic 6, analogy, 1 min (ends at 355.5)
**A balance changes when its weights move.**
Text: Equal loads balance the beam. / Moving one load outward tips the beam.
Labels: Schematic
Remember: Changing weights can change the response to the same input.
Screen: Flat 2D. Grey pivot supports a blue beam with equal weights at equal distances. Moves: orange weight slides outward for 1 s then the beam tips.
Steps: On arrival both weights lower onto opposite ends and the beam settles horizontally over 2 s. > The right weight slides from halfway along the arm to its outer end over 1 s. [Text 1] > The right end descends and the left rises until the beam rests against a stop. [Text 2] [Remember]
Data: illustration
Why here: Loads represent samples. Arm lengths represent weights and tilt represents the weighted difference.
Talk: Follow the right weight. | The loads stay equal. | A wavelet filter must satisfy constraints beyond this balance.

## 263. `adaptive-filter-definition` topic 6, definition, 1 min (ends at 356.5)
**A learnable wavelet uses filter weights adjusted during training.**
Text: Response = weight × sample difference. / 0.5 × (6 − 2) = 2.
Labels: Schematic
Remember: Training changes filter weights while the input record stays fixed.
Screen: Flat 2D. Blue sample bars of 6 and 2 units, grey weight dial and orange output ruler 0–4. Moves: dial turns from 1 to 0.5 in 2 s.
Steps: On arrival two samples rise to six and two while the output reaches four at weight one. > Turn the dial to 0.5 and shorten the output from four to two as the samples hold. [Text 1] > Carry the weight and samples into the expression, then attach the result to the output tip. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: The learnable-DWT study (E66) trains filter weights during learning; students need to know what a learnable wavelet is before its training is shown.
Talk: Use a scaled difference for this example. | A full filter bank needs additional constraints. | Compare two responses on one signal.

## 264. `adaptive-filter-signal` topic 6, signal, 1 min (ends at 357.5)
**A trained weight can change a vibration feature.**
Text: Samples 2, 6, 2, 4 give differences 4 and 2. / A weight of 0.5 gives responses 2 and 1.
Labels: Schematic
Remember: Check learned features on new runs and verify the filter bank still behaves as intended.
Screen: Flat 2D. Four blue samples on a 0–6 unit axis at 0, 1, 2, 3 ms. Two output stems per pass. Moves: reader travels one sample per second.
Steps: On arrival the reader records the first pair and raises the first output stem to four at weight one. > Read the second pair and raise the next stem to two beside the first. [Text 1] > Replay with weight 0.5, shortening both orange stems to two and one as each pair passes. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Students see the effect of a parameter change without assuming an accuracy gain.
Talk: Follow the output stems. | This is one possible update. | A smaller response alone tells us little about fault detection.

## 265. `edge-map-analogy` topic 6, analogy, 1 min (ends at 358.5)
**A local sorter can act before a parcel reaches a depot.**
Text: A parcel travels toward a distant depot. / A nearby reader diverts the next parcel sooner.
Labels: Schematic
Remember: Local processing can shorten the path to a decision.
Screen: Flat 2D. Blue belt bends toward a grey depot on the right. Orange gate near the left end. Moves: parcels roll right at one belt division per second.
Steps: On arrival a parcel moves past the open local gate toward the distant reader at the far end. > The first parcel reaches the depot after 4 s and the depot gate turns to divert it. [Text 1] > A second parcel reaches the local reader after 1 s and the near gate turns into the side path. [Text 2] [Remember]
Data: illustration
Why here: Parcels represent sensor records. Readers represent processors and gates represent decisions.
Talk: Follow the near gate. | Distance matters here. | A small computer can take longer to process data than a remote one.

## 266. `edge-map-definition` topic 6, definition, 1 min (ends at 359.5)
**An edge scalogram CNN reads a wavelet map near the machine.**
Text: Local delay = map time + model time. / 6 ms + 4 ms = 10 ms.
Labels: Schematic / Timer (ms)
Remember: Include map construction when budgeting time for local classification.
Screen: Flat 2D. Blue sensor beside a grey local processor with a map tile and sliding square reader. Moves: timer advances 5 ms per second.
Steps: On arrival a signal strip feeds from the sensor into the processor and the timer starts at zero. > The map fills from left to right as the timer reaches 6 ms and the reader engages. [Text 1] > Sweep the square across the map in 4 ms of model time. Move both times into the sum and pin 10 ms to the timer. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: Item 11.9.13 has no verified case yet (see no_source); this slide only defines the term.
Talk: CNN means convolutional neural network. | A small filter scans neighbouring map cells. | Now watch one such filter respond to a burst.

## 267. `edge-map-signal` topic 6, signal, 1 min (ends at 360.5)
**A local filter can highlight a short shop-floor burst.**
Text: A map row holds powers 0, 2, 3, 0. / A two-cell sum peaks at 5.
Labels: Schematic
Remember: Test local processing speed and classification accuracy on the target device.
Screen: Flat 2D. One blue scalogram row over four successive 1 ms cells. Grey two-cell filter with weights 1 and 1. Moves: filter advances one cell per second. Fill the cells with 0, 2, 3 and 0 in time order.
Steps: On arrival a signal cursor fills the map row from left to right as the short burst passes. > The filter covers the first two cells and raises a response stem to two below the row. [Text 1] > Slide right twice, raising stems to five and three. Hold an orange ring around the middle response. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: A moving filter connects the map to a possible CNN feature.
Talk: Follow the two-cell window. | A response is only one input to a decision. | What would an operator need to see?

## 268. `machine-twin-analogy` topic 6, analogy, 1 min (ends at 361.5)
**A shadow puppet can show where a hand moved.**
Text: One hand sets the expected shape. / The other bends a finger away from it.
Labels: Schematic
Remember: A reference helps locate the part of a pattern that changed.
Screen: Flat 2D. Two blue hand silhouettes on a pale screen, one fixed grey outline and one moving blue shadow. Moves: a finger bends down across one division in 2 s.
Steps: On arrival the moving hand approaches the fixed outline from below until the fingers line up. > The reference outline stays fixed while the hand holds the matching pose for 1 s. [Text 1] > One finger bends down and an orange bracket grows between the two fingertips over 2 s. [Text 2] [Remember]
Data: illustration
Why here: Outline represents a model prediction. Shadow represents a measurement and the gap represents a departure.
Talk: Watch one fingertip. | The reference supplies an expectation. | A machine model must update when the operating conditions change.

## 269. `machine-twin-definition` topic 6, definition, 1 min (ends at 362.5)
**A digital twin models a machine using its operating data.**
Text: Gap = measured vibration − predicted vibration. / 5 − 3 = 2 mm/s.
Labels: Schematic
Remember: A model mismatch can reflect a machine change or an inaccurate model.
Screen: Flat 2D. Blue speed gauge feeds a grey model beside a vibration sensor. Two bars span 0–6 mm/s. Moves: speed needle turns clockwise to 10 Hz in 2 s.
Steps: On arrival the needle rises to 10 Hz and passes the speed reading into the model. > At that speed the model bar rises to three and the measured bar to five over 2 s. [Text 1] > Carry five and three into the subtraction and place the orange two-unit bracket between bar tips. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: Item 11.9.14 has no verified case yet (see no_source); this slide only defines a digital twin.
Talk: Match operating conditions first. | The twin predicts a reference value. | Which part of the mismatch should trigger an alert?

## 270. `machine-twin-alarm` topic 6, definition, 1 min (ends at 363.5)
**An explainable alarm shows the evidence behind its warning.**
Text: The alarm triggers when the gap exceeds the limit. / 2 mm/s > 1 mm/s.
Labels: Schematic
Remember: Show the triggering band, time and rule so an operator can inspect the warning.
Screen: Flat 2D. Blue gap gauge from 0 to 3 mm/s with grey limit at 1 and linked orange band marker. Moves: pointer rises one unit per second.
Steps: On arrival the pointer moves from zero toward the limit with the alarm flag lowered. > The pointer crosses one and the flag rises beside the contributing vibration band. [Text 1] > Move two and one into the inequality and return the orange marker to the gap at two. [Text 2] [Remember]
Data: synthetic: worked teaching values
Why here: Item 11.9.14 has no verified case yet (see no_source); this slide only defines an explainable alarm.
Talk: Point to the limit. | This explains a rule, not a physical cause. | Now put the warning on a time axis.

## 271. `machine-twin-signal` topic 6, signal, 1 min (ends at 364.5)
**A warning can point back to a specific vibration burst.**
Text: The twin predicts 3 mm/s throughout. / The measured band reaches 5 mm/s at 2 s.
Labels: Schematic / 100–200 Hz
Remember: An explainable alarm identifies a departure for inspection without proving its cause.
Screen: Flat 2D. Time 0–4 s, vibration 0–6 mm/s in a 100–200 Hz band. Grey line at 3, blue triangular burst from 1 to 3 s peaking at 2 s. Moves: cursor advances one second per second.
Steps: On arrival both traces advance together to 1 s and the warning flag stays down. > The blue trace rises to five at 2 s. The flag lifts as the gap exceeds one at 1.5 s. [Text 1] > Run to 4 s, lowering the flag at 2.5 s. Retain a bracket over the interval above the limit. [Text 2] [Remember]
Data: synthetic: teaching example
Why here: Link the warning to the exact interval an operator can revisit.
Talk: Read the band and time. | Check whether the model used the right load. | Return to the two motor sensors.

## 272. `motor-investigation-close` topic 0, close, 1 min (ends at 365.5)
**Do both motor sensors support the same conclusion?**
Text: Part 10 estimates delay by cross-correlation. / Part 11 locates a short burst in each spectrogram. / Part 12 aligns the same recordings to compare the evidence.
Labels: Schematic / Vibration / Sound
Screen: Flat 2D. Two empty time axes for the same motor vibration and sound recordings, with a shared delay bracket. Moves: blue and grey cursors scan left to right over 3 s per pass.
Steps: On arrival the two cursors start at their separate time origins with no recorded values drawn. > Slide the sound ruler past the vibration ruler in 2 s to illustrate the lag search and leave the delay unspecified. [Text 1] > Scan both blank spectrogram axes and move separate search windows across them in 3 s without assigning burst times. [Text 2] > Slide the sound axis by the unspecified delay in 2 s. Hold both search windows without deciding whether the bursts match. [Text 3]
Data: illustration
Why here: Keep one unresolved comparison across the three parts.
Talk: Use the same recordings throughout. | Locate each burst independently. | Will the estimated delay bring the two events into agreement?
