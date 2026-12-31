# Time-Series Features and Signal Interpretation

Topic 1: Windows and level. Take-home: Choose a span before calculating. Compare centre, spread, extremes and vibration level.
Topic 2: Peaks and level. Take-home: Compare the largest excursion with a stated level. Look for a measurement ceiling.
Topic 3: Shape of readings. Take-home: Separate direction from extreme size. Keep the recording length with the result.
Topic 4: Fast changes. Take-home: Count threshold crossings, inspect neighbours and compare the speed of changes.
Topic 5: Muscle activity. Take-home: Compare total movement, turns and large steps. State the threshold for counts.
Topic 6: Order and repetition. Take-home: Count values or short patterns. Shift a copy when the question is repetition.
Topic 7: Decisions. Take-home: Keep measurement settings with each number. Compare several summaries and inspect the waveform.
Topic 8: Limits. Take-home: A number can hide timing, lose an event to averaging or change when operating conditions change.

## 1. `cover` topic 0, cover, 1 min (ends at 1)
**Time-Series Features and Signal Interpretation**
Labels: Signal / Decision
Screen: A strip of schematic dots and an empty tag on a pale background.
Steps: Bring the tag beside the strip and keep every dot visible.
Data: illustration
Why here: The cover puts the record and the decision in the same frame.
Talk: A sensor leaves a long record. | A person needs a way to read it. | We will keep returning from the number to the samples.

## 2. `road-map` topic 0, roadmap, 1.25 min (ends at 2.25)
**How we read a signal**
Labels: Windows and level / Peaks and level / Shape of readings / Fast changes / Muscle activity / Order and repetition / Decisions / Limits
Screen: House blue panel with eight cards and no visible separate title. Draw a frame, tall bar, tilted stack, bell, pencil, stencil, bearing and warning triangle in order.
Steps: Raise the frame, bar and stack cards together. > Bring up the bell, pencil and stencil, then the bearing and warning cards.
Data: illustration
Why here: The route moves from readings to choices and keeps the limits in view.
Talk: First choose which readings belong together. | Then describe level, extremes, shape and timing. | The bearing ties the choices together.

## 3. `why-features` topic 0, why, 1.5 min (ends at 3.75)
**Why should I learn time-series features?**
Text: A feature turns thousands of samples into one number that a person, a standard or a small chip can act on. / Each number hides something. / The waveform keeps the timing that one feature leaves out.
Labels: Record / One number / Schematic
Screen: A turbine wheel and factory machine run in separate schematic vignettes above an unscaled recorder, with the current window bracket beside its feature readout. Moves: the wheel and machine drive rotate steadily as the schematic samples feed from right to left at an even pace.
Steps: [Text 1] The turbine wheel revolves while a trailing bracket follows the newest samples, so students see a record condensed to one reading. > [Text 2] The factory drive continues turning as earlier samples clear the bracket, so students see how a single reading drops the order of past samples. > [Text 3] The bracket keeps advancing through the waveform while the cursor retraces a past interval, so students can compare the summary with its source.
Data: E50 and E51; schematic concept drawing
Why here: The same act of compression sets up the operating limit and the equal-level comparison.
Talk: Ask what a number makes easier to see. | The turbine case shows an available number. | The noise case shows information that a level leaves behind. | The running vignettes are schematic. Connecting the cases to one-number compression is our teaching link.

## 4. `turbine-warning` topic 0, why, 1.75 min (ends at 5.5)
**The turbine’s vibration number was far above its limit.**
Text: August 2009, Unit 2: bearing vibration reached 840 µm peak-to-peak at failure. The stated maximum was 160 µm. / Report: vibration above the limit. Weak step: nobody acted on the number (5.1). / Compare the vibration feature with its limit before deciding how to act.
Labels: 160 µm maximum / 840 µm at failure / Schematic
Screen: Unit 2 at left, with a fixed comparison of the reported amplitude and its stated maximum at right. Moves: the schematic turbine turns clockwise at a steady presentation speed throughout the comparison.
Steps: [Text 1] The turbine turns evenly while the two fixed report marks stay at their stated heights, so students compare peak-to-peak amplitude with the maximum. > [Text 2] The runners keep revolving at the same speed under the fixed report values, so students see why a threshold needs a decision. > [Text 3] The turbine completes another even revolution beside the fixed marks as students read the rationale for comparing against a limit.
Data: E50; reported log value and stated limit
Why here: Students see a decision that could use the number and a recorded failure to act on it.
Talk: The plant was Sayano-Shushenskaya. | The new monitoring system was running but had not been accepted for continuous operation. | Fatigue of the cover bolts was the physical cause. | Would one number always tell us enough?

## 5. `equal-noise` topic 0, why, 2 min (ends at 7.5)
**Workers exposed to the same noise level had different hearing outcomes.**
Text: Among 341 factory workers, hearing loss was more frequent in complex noise at the same exposure level. / Report: impacts at equal level. Missing from level alone: distribution shape (5.1, 5.3). / Distribution shape can reveal impacts that the overall level hides.
Labels: Steady noise / Noise with impacts / Schematic
Screen: Two schematic production machines beside walking workers. The exposure comparison is static and carries no reconstructed recordings. Moves: workers walk left to right at a steady pace while both machine drives rotate at constant speed.
Steps: [Text 1] The workers walk past the two spinning machines while exposure stays matched in the report comparison, so students distinguish exposure level from outcome. > [Text 2] The workers continue along the production line as both drives keep turning, and students recall that impacts can differ at equal exposure. > [Text 3] The workers keep walking as the drives turn, and students connect the reported difference with the need for a shape feature.
Data: E51; group association in a Chinese factory-worker study
Why here: The shared bracket makes clear how the same level can support the wrong comparison.
Talk: There were 178 workers in complex noise and 163 in steady noise. | The association does not establish causality. | We will return to this comparison when we interpret kurtosis. | How early might a different summary mark a change?

## 6. `cell-lead` topic 0, why, 1.5 min (ends at 9)
**A later calculation marked a faulty cell 240 seconds earlier.**
Text: On data from one electric-vehicle accident, a feature marked cell 25 before a clear voltage drop. / Report: 240 s calculated afterwards on recorded data (5.6). / An order or irregularity feature can help review what a level trace alone leaves unclear.
Labels: Cell 25 / Clear voltage drop / Schematic
Screen: Schematic cell 25 beside two fixed retrospective annotations. The cursor sits on an unnumbered timeline. Moves: the cursor sweeps left to right at an even display speed beneath the two reported annotations.
Steps: [Text 1] The retrospective cursor sweeps past the two paired annotations as students identify the cell and the voltage reference. > [Text 2] It traverses the interval again at the same display speed, so students read the comparison as an analysis of saved data. > [Text 3] The cursor continues beyond both annotations as students see how a retrospective feature can put readings in context.
Data: E52; retrospective comparison of two points on recorded data
Why here: This example assigns the lead time to an analysis of a record rather than to a warning system in service.
Talk: The feature used cell voltage and temperature. | One accident supplies this example. | The calculation was retrospective. | Could a pretrained model take over the job?

## 7. `ai-question` topic 0, why, 2.25 min (ends at 11.25)
**Does AI make this unnecessary?**
Text: Pretrained models often forecast well with little tuning. / In simulated engines, a small neural network ranked degradation risk better than MOMENT. / Reports: results depend on the task (5.7). / Use features when the task benefits from a readable summary.
Labels: Forecasting / Risk ranking / Schematic
Screen: Unscaled schematic inputs for forecasting and simulated engine ranking flank the fixed report comparison, with AUROC marks at 0.957 and 0.731. Moves: an unscaled input trace scrolls left evenly while a schematic engine rotor turns clockwise at constant speed.
Steps: [Text 1] Fresh samples enter the forecasting strip at the right, so students recognise the input to a forecast. > [Text 2] The engine rotor carries its keyway past the same point as the risk-ranking comparison is read, so students distinguish this task from forecasting. > [Text 3] The trace keeps scrolling alongside the turning engine, so students connect the model choice to what each task asks. > [Text 4] The rotor keeps turning as samples continue feeding through the two views, so students can place a readable summary in the task they need.
Data: E8 and E53; two separate comparisons
Why here: Keeping tasks on separate panels prevents the engine result from becoming a claim about handcrafted features.
Talk: Forecasting predicts future readings. | The small network in the engine test is a fitted neural network. | Neither study covers all tasks. | What if the next machine is different?

## 8. `new-bearing-limit` topic 0, why, 1.5 min (ends at 12.75)
**A result on known bearings may fail on the next one.**
Text: Related bearing recordings can appear in both training and test, making reported results look better. / Study: separate by bearing to test transfer (5.8). / A bearing-level split tests whether the result transfers to a different bearing.
Labels: Training / Test / Same bearing / Schematic
Screen: Two schematic test bearings with visible identity marks and a static split diagram. The same colour denotes the same physical bearing across recordings. Moves: both shafts revolve clockwise at a steady schematic speed while each unscaled recorder feeds to the left.
Steps: [Text 1] One bearing turns as two recorder lanes consume its schematic signal, so students see how recordings can share one physical origin. > [Text 2] A second bearing revolves while its own stream feeds the held-out lane, so students see the meaning of a split by bearing. > [Text 3] Both shafts turn in their respective streams as students track which bearing is genuinely new to the test.
Data: E54; schematic illustration of reported leakage and proposed split
Why here: The two IDs show how a test can look independent while reusing recordings from the same machine.
Talk: Cutting one record into two piles can leave related data in both. | The abstract proposes separating bearings. | Now we start with the most basic choice: which samples to use.

## 9. `segment-and-level` topic 1, outline, 1 min (ends at 13.75)
**Windows and level**
Text: Choose a span before calculating. Compare centre, spread, extremes and vibration level.
Screen: Eight-card blue outline. Keep covered and current cards at full opacity and future cards at 40%. Enlarge the frame drawing on the active card.
Steps: Bring the frame forward and brighten its border where it encloses a short strip.
Data: illustration
Why here: Students need to see that every summary begins with a choice of samples.
Talk: First mark the part of the record we will use. | Then ask a question that one number can answer. | Some answers ignore rare events.

## 10. `why-fixed` topic 1, why, 1.1 min (ends at 14.85)
**Why learn fixed windows? A sleep stage gets one 30-second label.**
Text: WHO describes 30 s scoring epochs. / A stage occupying more than half the epoch supplies its label. / Fixed windows give the scorer a consistent unit to label.
Labels: 30 s epoch / Schematic
Screen: Sleep-scoring strip and fixed epoch rails. Moves: an unscaled recording cursor travels uniformly from left to right through each 30 s epoch.
Steps: [Text 1] The cursor sweeps from one fixed boundary to the next so students see an epoch as a complete segment. > [Text 2] The same sweep traces the schematic majority span inside its rails, so students can locate the part that decides the label. > [Text 3] The cursor crosses into the next bounded interval, so students see how a fixed window supplies one scoring decision.
Data: E36; guideline and schematic majority rule
Why here: Sleep scoring needs a repeatable unit of time before it produces a label.
Talk: An epoch is one scoring segment. | The rule uses duration within the segment. | Notice who sets the boundaries before the label is computed.

## 11. `train-frame` topic 1, analogy, 1.2 min (ends at 16.05)
**One train pane frames only part of the view.**
Text: Posts outside the pane stay out of the count.
Labels: Train pane / Passing posts
Remember: A window selects a contiguous part of the record for one calculation.
Screen: Blue train pane passing an amber line of evenly spaced posts, four visible per stop. Moves: the carriage rolls left to right at an even illustrative pace between stops.
Steps: [Text 1] The carriage rolls past the poles so students see entries at the leading edge and departures at the rear. > [Remember] It rolls a full pane width to the next stop so students see a fresh group of four poles.
Data: illustration
Why here: The pane is sample membership, posts are samples and the width sets how many can enter.
Talk: Count the posts you can see at each stop. | Real samples have values as well as positions. | We set the step size ourselves when calculating.

## 12. `fixed-window` topic 1, definition, 2 min (ends at 18.05)
**A window is a consecutive group of samples.**
Text: Fixed blocks move by one full block each time. / At 4 samples/s, 4 samples cover a 1 s block.
Labels: Sample index / Block width N
Remember: Nonoverlapping fixed blocks assign each included sample to exactly one block.
Screen: Twelve index dots on one line under a blue four-position bracket. Moves: a recorder feeds dots left at four dots per display second while the bracket advances by a full block.
Steps: [Text 1] The first four dots stream underneath the bracket, which advances a complete block after the fourth dot, so students see the contiguous grouping. > [Text 2] The next four dots feed in while the first block sends its count and sample rate into the division, making one second. > [Remember] The last block advances into place while its duration drops over the indices it covers, showing equal block lengths.
Data: synthetic: twelve teaching positions
Why here: The exact end indices show adjacent blocks share no samples, avoiding an inclusive-boundary error.
Talk: A block contains four samples here. | Its duration is four sample periods, although the first and last timestamps are three periods apart. | A short event can straddle a block boundary.

## 13. `fixed-window-signal` topic 1, signal, 1.4 min (ends at 19.45)
**A short event can fall across two blocks.**
Text: Samples 4 and 5 belong to different blocks.
Labels: Sample index / Acceleration m/s²
Remember: A fixed boundary can split one event across two calculations.
Screen: Blue eight-stem replay over indices 1–8, −1 to 4 m/s². Block boundaries after indices 4 and 8. Moves: samples feed left at one per display beat and the fixed-block cursor advances with them.
Steps: The first stems travel left under the advancing cursor so students see the first block fill. > [Text 1] The two tall stems arrive on either side of the boundary, so students see one event split across blocks. > [Remember] The second block keeps filling beyond the tall stems as the first exits, showing what the boundary leaves apart.
Data: synthetic: two adjacent event samples
Why here: The divided stems give a reason to move by less than one block.
Talk: The boundary is set by our computation. | There is no physical break between the two event samples. | A smaller step gives another view of this pair.

## 14. `why-slide` topic 1, why, 1.1 min (ends at 20.55)
**Why learn sliding windows? Wearable activity labels need a suitable span.**
Text: A body-sensor study found that 1–2 s balanced speed and accuracy best in its tests. / Sporadic activities were harder to capture this way. / A sliding window must span enough of the movement to support a label.
Labels: Tested balance / 1–2 s / Schematic
Screen: Walking wearer beside an unscaled recording strip and fixed 1–2 s study annotation. Moves: the wearer walks left to right at a steady pace and an unscaled cursor advances alongside.
Steps: [Text 1] The wearer walks while a cursor advances through a schematic recording, so students identify the span studied. > [Text 2] The walker continues at the same pace while the strip scrolls, so students distinguish the study limitation from the schematic. > [Text 3] The cursor sweeps onward as the walking continues, so students see why a span must represent the activity.
Data: E6; body-worn activity study
Why here: A real implementation chose its duration from a trade-off rather than treating all segment sizes as equal.
Talk: The recommendation came from the activities and sensors in that study. | The paper questions use for sporadic activities. | We now separate frame width from how far it moves.

## 15. `moving-window` topic 1, definition, 1.9 min (ends at 22.45)
**A sliding window can keep samples from its previous position.**
Text: Overlap is the sample count shared by consecutive frames. / Length N = 4, step h = 2, overlap = N − h = 2.
Labels: Old frame / New frame / Shared pair
Remember: With step h smaller than length N, consecutive windows share N − h samples.
Screen: Indices 1–6, a solid four-dot bracket and a dashed previous position. Amber marks the shared pair. Moves: the sample stream advances one position per beat and the bracket steps right after every second addition.
Steps: [Text 1] Four dots enter the bracket and the next two push it to indices 3–6, so students see which two stayed inside. > [Text 2] The sliding frame carries its width and step into the subtraction, and the result lands on the shared pair. > [Remember] The dots keep feeding as the sweep repeats, so students notice a half-window step preserves half the membership.
Data: synthetic: six teaching positions
Why here: Holding the old frame in place makes overlap a count of shared samples rather than a visual impression.
Talk: The same pane now moves less than its width. | When the step equals the length there is no overlap. | Repeated samples mean neighbouring results are related.

## 16. `moving-window-signal` topic 1, signal, 1.5 min (ends at 23.95)
**A two-sample step can keep the short event together.**
Text: Samples 4 and 5 both fit in the frame from 3 to 6. / Shared readings make adjacent results related.
Labels: Sample index / Acceleration m/s²
Remember: Overlap can capture an event together, but neighbouring summaries then reuse some samples.
Screen: Eight-stem event replay on −1 to 4 m/s² with dashed previous positions. Moves: the waveform feeds right to left one stem per beat and the bracket advances in two- or four-stem steps.
Steps: The stems feed into the first bracket so students can count the distance to its next position. > [Text 1] The next two arrivals push the bracket to indices 3–6, so students see the two tall stems together. > [Text 2] The next step carries two earlier readings onward, making the shared membership visible. > [Remember] The recorder replays under the selected step size so students compare how the event travels through the frames.
Slider: Step mode buttons: 2 or 4 samples; start at 2
Data: synthetic: same two-sample event
Why here: Reusing the same trace isolates the effect of the step size.
Talk: The event itself has not moved. | Only the membership of the frame changes. | The step button shows the earlier split again.

## 17. `feature-definition` topic 1, definition, 1.5 min (ends at 25.45)
**A feature is one number that describes a chosen property of a window.**
Text: Samples 3 to 6 hold 0, 4, 4, 0 m/s². / Largest reading: 4 m/s². It does not say when the event came.
Labels: Sample index / Acceleration m/s² / Feature
Remember: A feature describes one property of a window and drops the rest. Keep the source record.
Screen: Eight-stem event plot, indices 1–8 and −1 to 4 m/s², with a blue four-sample bracket and a peak readout. Moves: the recorder advances one stem per beat and the bracket advances by two once it has a complete group.
Steps: [Text 1] The bracket moves onto samples 3–6 as the second tall stem arrives, so students see the complete group. > [Text 2] Both tall stems sweep under the maximum ruler and one value travels to the readout, so students see how the location disappears. > [Remember] The next stems enter and the complete-window peak is recalculated, showing how the summary follows the window.
Data: synthetic: same two-sample event
Why here: Students need the central word of the lecture before they meet the first feature, and this window already lies on the screen. The fading positions show at once what a feature leaves out.
Talk: The property comes first: here we asked how large the readings get. | A different question gives a different feature from the same four samples. | A person or a small chip can compare one number much faster than a whole record. | Keep the record, because the number has lost the timing.

## 18. `why-centre` topic 1, why, 1.1 min (ends at 26.55)
**Why learn the mean and median? A gust cannot name a hurricane.**
Text: The hurricane threshold is a 1-minute mean wind of 64 knots. / A short gust alone does not decide the name. / The mean describes sustained wind. The median offers a separate typical-value summary.
Labels: 1 minute / 64 knots / Schematic
Screen: Schematic windsock with a separate minute-average threshold reference. Moves: air ribbons stream left to right at a steady illustrative pace while the windsock flutters.
Steps: [Text 1] Wind streams through the windsock as the reference stays fixed so students read the averaging interval. > [Text 2] The fabric flutters in the continuing flow so students distinguish an instantaneous movement from the threshold rule. > [Text 3] The ribbons keep travelling as the clock hand sweeps through its schematic interval, so students see why the definition needs a mean.
Data: E31; glossary rule, schematic icons
Why here: The standard gives a concrete choice of centre and purpose before students compare two definitions.
Talk: The glossary specifies a one-minute mean, not a median. | The median comparison is our teaching question. | Keep the time span attached to the reported number. | The hurricane definition uses the mean. The comparison with a median is our classroom link.

## 19. `sharing-parcels` topic 1, analogy, 1.5 min (ends at 28.05)
**Sharing blocks and sorting stacks answer different questions.**
Text: Sharing keeps the total. Sorting keeps every original stack.
Labels: Equal share / Middle pair
Remember: Mean preserves the total in an equal share. Median depends on ordered position.
Screen: Two benches each hold stacks of 1, 1, 3 and 7. Moves: blocks travel one per beat across the left bench while right-hand stacks roll into height order.
Steps: [Text 1] High stacks give blocks to low stacks on the left as whole stacks roll into rank on the right, so students compare which objects change height. > [Remember] The left reaches equal height as the right middle stacks slide together, letting students compare an equal share with the middle pair.
Data: illustration: block heights for comparison
Why here: Blocks are values, the level line is equal sharing and the central pair is ordered rank. The two benches keep the operations distinct.
Talk: You know these centres from Part 4. | The tall stack supplies many blocks but only one rank. | The analogy uses whole positive blocks. Readings can be negative and fractional.

## 20. `window-mean` topic 1, definition, 1.55 min (ends at 29.6)
**The mean gives each sample an equal share of the total.**
Text: Mean = sum of samples ÷ sample count. / For −2, −1, +1, +2, the mean is 0 m/s².
Labels: Acceleration m/s² / Equal share
Remember: A zero mean can result from cancellation between large positive and negative readings.
Screen: Four signed stems at ±2 m/s², with a blue trailing bracket and a tray for signed unit chips. Moves: stems feed left one per beat while chips travel down from the complete frame.
Steps: [Text 1] Positive and negative chips descend from the four run-in stems and pair off, so students see the addition. > [Text 2] The remaining total travels into the division by the sample count and zero returns as an overlay at the centre. > [Remember] The recorder replays behind the complete frame so students can see the same balance form again.
Data: synthetic: four teaching readings
Why here: Opposite chips expose cancellation in a signal, which the stack analogy could not show.
Talk: You know the mean from Part 4. Here its inputs come from one window. | All four samples get equal weight. | Zero mean leaves the swing amplitudes unknown.

## 21. `window-median` topic 1, definition, 1.6 min (ends at 31.2)
**The median is the middle of the ordered sample values.**
Text: Odd count: middle value. Even count: halfway between the two middle values. / (−1 + 1) ÷ 2 = 0 m/s².
Labels: Sorted values / Middle pair
Remember: A very large sample can move the mean while leaving the median’s middle ranks unchanged.
Screen: A four-stem running strip above a sorted row and a mark midway between the middle ranks. Moves: the four values arrive at one per beat and their copies slide horizontally into rank.
Steps: [Text 1] Each arriving stem sends a copy down into rank, so students see which positions count as the middle. > [Text 2] The middle pair rolls together and its values travel into the average, which drops back between the two stems. > [Remember] Another sweep sends the same values into rank in recorder order, so students see why position in the recording is irrelevant.
Data: synthetic: same four teaching values
Why here: Sorting copies preserves time order and separates a rank-based answer from sharing.
Talk: You know the median from Part 4. Sort the values of this window only. | The middle can be a value nobody recorded. | The next comparison keeps these centres and changes one reading.

## 22. `centres-on-record` topic 1, signal, 1.4 min (ends at 32.6)
**One changed sample can separate the two centres.**
Text: Record D: both centres are 0 m/s². / Replace the seventh value by 20: mean 2.25, median 0.
Labels: Sample index / Acceleration m/s²
Remember: If a replacement stays beyond the middle ranks, the median can remain fixed while the mean changes.
Screen: Two D traces on matched −2 to 20 m/s² axes, trailing eight-sample windows and centre indicators. Moves: both recorders feed left one stem per beat and their centre lines respond to each complete window.
Steps: [Text 1] The calm recordings feed until eight samples fill both frames, so students see the mean and median coincide at zero. > [Text 2] The changed seventh stem rises to 20 on the lower replay and pulls the mean up once the frame is full, while the median holds. > [Remember] Both streams replay and the spike enters again, so students can compare the two centres at the same position.
Data: synthetic: shared D and D with one spike
Why here: A single substitution separates the centres with all other values held fixed.
Talk: The total grows by eighteen across eight samples. | The two central values are still −1 and +1. | Neither centre reports the new high point directly.

## 23. `why-spread` topic 1, why, 1.15 min (ends at 33.75)
**Why learn spread? A study linked low beat-interval SD with risk.**
Text: In a small sepsis study, SD of 17 ms or less in a 20-minute recording went with higher mortality risk. / Spread summarises how much the intervals between beats vary.
Labels: 20-minute record / 17 ms cut-off / Schematic
Screen: A drawing of a heart beside an unscaled cursor and fixed reported SD cutoff. Moves: the schematic heart contracts and relaxes at a steady illustrative beat while the cursor travels right.
Steps: [Text 1] The heart keeps contracting while an unscaled recording cursor runs, so students distinguish the cohort statistic from the picture. > [Text 2] The cursor traverses the observation strip beside successive contractions, so students see why a spread of intervals describes a property a single beat cannot.
Data: E37; cohort association from the abstract
Why here: Spread answers whether intervals vary, even when their centre alone tells little.
Talk: The paper describes a cohort result. | The uncertainty was wide. | A single patient’s outcome cannot be inferred from this number.

## 24. `window-variance` topic 1, definition, 1.75 min (ends at 35.5)
**Variance is the mean squared distance from the mean.**
Text: D: squared distances total 20 (m/s²)². / Variance = 20 ÷ 8 = 2.5 (m/s²)².
Labels: Mean 0 / Eight samples
Remember: Population variance divides total squared departures by the number of samples N.
Screen: D on ±2 m/s² with a complete-window bracket and squares rooted at the mean line. Moves: the eight stems feed left one per beat and the squared distances flow downward during the calculation.
Steps: [Text 1] D runs into the bracket and the distances from its mean grow into area squares, so students can count the total area. > [Text 2] The areas flow into the numerator and the sample count into the denominator, and the average returns beneath the complete window. > [Remember] The recorder starts another pass while the area squares contract and reform, keeping the squared unit visible.
Data: synthetic: shared D, population calculation
Why here: The square tiles show why large departures have more influence and why the units change.
Talk: The centre is zero for this record. | Every sample supplies one squared departure. | We describe the entire window, so divide by eight.

## 25. `window-sd` topic 1, definition, 1.45 min (ends at 36.95)
**Standard deviation puts spread back in the original unit.**
Text: SD = √variance. / For D, SD = √2.5 = 1.58 m/s².
Labels: Square area 2.5 / Side 1.58
Remember: Take the square root of variance to express spread in the signal’s unit.
Screen: D window and its variance square beside the original-unit ruler. Moves: the D recorder feeds left at one sample per beat while the variance square projects its side down onto the ruler.
Steps: [Text 1] The window fills as the mean-square area grows from its distances, then the square projects its side to show the root operation. > [Text 2] The area value feeds into the root and its result travels back to the original-unit scale beside the trace. > [Remember] A new sweep redraws the distances as the side guide follows the same spread, so students see the return to m/s².
Data: synthetic: shared D, population calculation
Why here: Changing the area into its side length gives a reason for the square root.
Talk: You know standard deviation from Part 4. Here it measures spread within the selected window. | The units return to acceleration. | Hold this value for comparison with an offset record.

## 26. `spread-with-offset` topic 1, signal, 1.45 min (ends at 38.4)
**Lifting the whole record keeps the same spread.**
Text: D and D + 4 both have SD 1.58 m/s².
Labels: Sample index / Acceleration m/s²
Remember: A constant offset moves the mean while preserving every departure from that mean.
Screen: Two D strips on a shared −2 to 6 m/s² scale and complete-window centre guides. Moves: each stream feeds left at one stem per beat and the upper replay rises by four units with its centre.
Steps: The original stems advance under their centre guide so students can track an individual distance. > [Text 1] The translated replay rises with its centre as the eight stems arrive, so the attached distance arrows retain their lengths. > [Remember] Both streams replay side by side and recalculation returns the same spread despite their different centres.
Data: synthetic: shared D and its +4 offset variant
Why here: The stable arrow lengths separate the effect of a shift from a change in spread.
Talk: Every distance to the record’s own mean is unchanged. | Variance stays 2.5 too. | An absolute measurement from zero will behave differently.

## 27. `why-extremes` topic 1, why, 1.1 min (ends at 39.5)
**Why learn peaks? A dam and its ridge gave different values.**
Text: At Pacoima Dam in 1971, one record reached 1.17 g. / Removing the ridge effect in a calculation gave 0.4 g. / A peak records the largest motion at its location.
Labels: Recorded 1.17 g / Calculated 0.4 g / Schematic
Screen: Schematic sectional ridge and fixed measured and calculated peak markers. Moves: a schematic survey cursor travels left to right across the ridge at constant display speed.
Steps: [Text 1] The cursor traverses the ridge profile towards the marked station, so students locate the measurement setting. > [Text 2] It continues across the ridge as the fixed hollow and filled marks are compared, so students distinguish derived and recorded amplitudes. > [Text 3] The cursor retraces the ridge slope, so students see why peak size needs measurement context.
Data: E32; historical report, schematic ridge
Why here: Paired marks foreground the distinction between what the instrument recorded and a derived estimate.
Talk: The smaller value is a calculation. | Mounting location affects what is measured. | Here the reported number is a peak. We next compare two ways to describe extremes. | The cursor scans a schematic ridge. The solid and hollow marks report measured and calculated values respectively.

## 28. `tallest-and-shortest` topic 1, analogy, 1 min (ends at 40.5)
**Lowering one platform changes the span under the roof.**
Text: The roof height stays fixed.
Labels: Roof / Lowest platform
Remember: An extreme from zero and the span between two extremes answer different questions.
Screen: Three parcel platforms and a fixed top beam at height 4. Moves: the lowest platform descends at a steady lift speed while the top beam stays fixed.
Steps: [Text 1] The bottom platform lowers as the ruler between it and the roof lengthens, so students see the span grow from only one end. > [Remember] The platform rises back at the same speed and the span shortens, so students see the roof height need not change.
Data: illustration
Why here: Roof and low platform stand for highest and lowest values. The floor is a reference that this analogy keeps below all objects.
Talk: The same roof height can sit above different clearances. | The span uses two endpoints. | Real readings may fall below their zero reference too.

## 29. `peak-span` topic 1, definition, 1.65 min (ends at 42.15)
**Peak-to-peak measures the full span between extremes.**
Text: Minimum = smallest value. Maximum = largest value. / D: 2 − (−2) = 4 m/s². Absolute peak = max of magnitudes = 2 m/s².
Labels: Acceleration m/s² / Full span
Remember: Peak-to-peak subtracts the minimum from the maximum. Absolute peak uses the largest magnitude from zero.
Screen: D on ±2 m/s², with two rulers for the full span and the distance from zero. Moves: stems stream left one per beat while the guides extend from the extremes of the completed frame.
Steps: [Text 1] The D stems file into the bracket, then the extreme guides travel to the lowest and highest stems, so students locate both endpoints. > [Text 2] The endpoints feed into the subtraction as the full-span ruler expands and the separate zero-based ruler extends to magnitude two. > [Remember] The record replays as both rulers follow the completed frame, separating the full span from the maximum magnitude.
Data: synthetic: shared D
Why here: Showing both arrows on one scale prevents confusion between the full span and an absolute peak.
Talk: You know minimum and maximum from Part 4. Use only this window here. | The largest magnitude could be a negative reading. | A negative lowest reading is subtracted with its sign.

## 30. `extremes-with-offset` topic 1, signal, 1.4 min (ends at 43.55)
**A shift changes the absolute peak but keeps the span.**
Text: D + 4 has an absolute peak of 6 m/s². / The peak-to-peak span stays 4 m/s².
Labels: Sample index / Acceleration m/s²
Remember: A constant offset preserves peak-to-peak but can change absolute peak.
Screen: D and D + 4 on common −2 to 6 m/s² axes, zero line and a translating span bracket. Moves: stems feed left once per beat while the offset view lifts steadily.
Steps: [Text 1] The replay rises as its new top approaches 6, so students track the growing distance from fixed zero. > [Text 2] The interval bracket rises at the same rate as the stems beneath it, so students see its length stay fixed. > [Remember] Both replays advance with the two rulers recalculating at complete windows, so students compare which measurement shifts.
Data: synthetic: shared D and +4 variant
Why here: Students can see one arrow change length while the other changes position only.
Talk: The difference between any pair is unchanged by the shift. | The largest magnitude now lies farther from zero. | That reference choice will matter for comparing peaks with level.

## 31. `why-rms` topic 1, why, 1.25 min (ends at 44.8)
**Why learn RMS? A vibration law defines action and limit values.**
Text: Great Britain: hand-arm vibration action value 2.5 m/s², limit 5 m/s². / Both values use 8-hour exposure. / RMS measures vibration size for comparison with exposure limits.
Labels: Action 2.5 m/s² / Limit 5 m/s² / Schematic
Screen: Schematic handheld tool beside a static regulatory comparison. Moves: its eccentric rotor turns clockwise at a steady illustrative rate, making the housing tremble around its centre.
Steps: [Text 1] The eccentric rotor drives a small oscillation in the handle while students read the action and limit values. > [Text 2] The rotor continues turning beside an exposure clock that sweeps steadily, so students see the role of exposure duration. > [Text 3] The housing keeps moving around its centre as the clock advances, illustrating why a size measure belongs in the comparison.
Data: E10; Regulation 4 and Schedule 1 as originally made
Why here: A standard gives a use for the magnitude measure, and its time label prevents mixing daily values with a single reading.
Talk: These are Great Britain’s daily exposure values as originally made. | The rule uses RMS acceleration in three directions and exposure duration. | Our classroom calculation uses one short trace in one direction.

## 32. `walking-out-and-back` topic 1, analogy, 1.2 min (ends at 46)
**Walking out and back takes effort at zero net distance.**
Text: Two metres out. Two metres back.
Labels: Start / Turnaround
Remember: Large swings can cancel in the mean while still contributing to overall vibration.
Screen: A walker on a marked two-metre floor strip with outlined return footprints. Moves: the walker paces right to the turnaround then left to the start at the same walking speed.
Steps: [Text 1] The walker steps two metres out, turns and retraces the route, so students see activity in both directions. > [Remember] Another out-and-back pass consumes the same effort on the return, so students distinguish signed change from movement size.
Data: illustration
Why here: Opposing trips map to signed swings and the footprints preserve both contributions. Effort makes cancellation intuitive before the formula.
Talk: The two legs of the trip cancel as displacement. | Both legs still happened. | Walking effort is not a square-law measurement. The calculation comes next.

## 33. `root-mean-square` topic 1, definition, 2.2 min (ends at 48.2)
**RMS measures the size of swings around zero.**
Text: RMS = √(mean of squared samples). / B: √((16 + 16) ÷ 8) = 2.00 m/s².
Labels: Sample index / Acceleration m/s²
Remember: RMS keeps the original unit and equals SD when the mean is zero.
Screen: B on ±4 m/s² and an eight-sample window above the square and root calculation. Moves: B advances left one stem per beat and unsigned areas descend from the filled frame.
Steps: [Text 1] Each signed stem runs in and projects a square with positive area, so students see both swing directions count. > [Text 2] The two equal areas flow into the sum after the last stem and the root result returns to B on the acceleration scale. > [Remember] B replays with the complete-window readout beside it, showing zero crossings and sign cannot cancel RMS.
Data: synthetic: shared B, population calculation
Why here: Separating area from length makes the calculation visible while returning acceleration units at the end.
Talk: The negative stem contributes sixteen, just like the positive stem. | Include all six zeros in the divisor. | RMS² equals mean² plus SD². At mean zero, RMS equals SD.

## 34. `same-rms` topic 1, signal, 1.8 min (ends at 50)
**The same RMS can hide very different peaks.**
Text: A smooth and B two impacts both read 2.00 m/s² RMS. / Their absolute peaks are 2.83 and 4.00 m/s².
Labels: Sample index / Acceleration m/s² / Smooth A / Two impacts B
Remember: Two records can have equal RMS even when one has substantially larger peaks.
Screen: A and B on common ±4 m/s² axes, matched eight-sample frames and RMS and peak guides. A marked shaft sits beside A. Moves: the shaft turns clockwise once per eight sample beats and draws one cycle of A while both recorders feed left one stem per beat.
Steps: [Text 1] A undulates while B enters as isolated tall stems, so students see equal RMS once both windows fill. > [Text 2] The peak guides extend from zero as standout stems pass the cursor, so students compare their heights. > [Remember] The two traces replay together as the feature lines settle again, making the difference between level and peak visible.
Data: synthetic: shared A and B, illustrative acceleration
Why here: The matched scale reveals an information loss that gives the next topic a purpose.
Talk: Both sums of squares equal thirty-two. | The larger peak can still matter mechanically. | A level badge cannot tell you whether the peaks repeat.

## 35. `why-muscle-magnitudes` topic 1, why, 1.05 min (ends at 51.05)
**Why learn magnitude summaries? A prosthesis study used two.**
Text: Researchers used 200 ms muscle-signal windows. / They calculated mean absolute value and the log detector among several inputs. / The two features summarise how much muscle activity is in each window.
Labels: 200 ms / Inputs / Schematic
Screen: A schematic prosthesis beside an unscaled muscle-signal recorder and a 200 ms method annotation. Moves: the prosthetic fingers open and close at a gentle demonstration pace while the cursor sweeps right.
Steps: [Text 1] The fingers flex as the unscaled recorder runs through the labelled interval, illustrating the method input. > [Text 2] The fingers extend while the cursor sweeps onward, so students connect the same window to two summaries. > [Text 3] The hand closes again as another trace segment moves past, showing how magnitudes can be summarised in more than one way.
Data: E15; method, no gain assigned to either input
Why here: This case explains why two magnitude summaries might enter the same design.
Talk: The study used both among several candidates. | We look at what they calculate. | The source provides no isolated advantage for either here.

## 36. `small-and-big-parcels` topic 1, analogy, 1.15 min (ends at 52.2)
**A nearly empty parcel can change a combined score.**
Text: A simple total and a linked product react differently to one small parcel.
Labels: Filled parcels / Nearly empty parcel
Remember: A geometric summary gives near-zero magnitudes more influence than an ordinary average does.
Screen: Two matching sets of transparent parcels drain into an addition vessel and a product pictogram. Moves: one parcel in each set drains downward at an even trickle while both outputs track its fill.
Steps: [Text 1] One parcel drains as the sum vessel falls slightly and the product volume contracts, so students compare the influence of a nearly empty parcel. > [Remember] The same parcel refills and the product volume grows back, so students see why one small input weighs more in the product.
Data: illustration
Why here: Fill levels represent magnitudes. The linked string stands for a product, while the stacked card stands for a sum.
Talk: An empty parcel contributes nothing to the total but collapses a product. | The picture only shows the direction of change. | The square-root or log steps need their own numerical example.

## 37. `mav-definition` topic 1, definition, 1.45 min (ends at 53.65)
**Mean absolute value averages the magnitudes.**
Text: MAV = mean of absolute sample values. / B: (4 + 4) ÷ 8 = 1.00 m/s².
Labels: Magnitude / Eight samples
Remember: MAV keeps the sensor unit and cannot cancel positive and negative readings.
Screen: B on ±4 m/s² above a magnitude lane and eight-sample bracket. Moves: stems feed in from the right one per beat and negatives pivot about zero into the magnitude lane.
Steps: [Text 1] The negative pulse pivots up as B fills the window, so students see it contributes the same magnitude as its positive counterpart. > [Text 2] The two heights travel into the sum when the frame fills, and the divided result returns beside the magnitude lane. > [Remember] The replay feeds another set beneath the same bracket and the full-frame average updates, showing the contribution from zeros.
Data: synthetic: shared record B
Why here: Reflecting the negative stem distinguishes rectification from squaring.
Talk: The sign is gone before averaging. | All zero readings remain in the count. | Compare the result with RMS 2.00 from the same samples.

## 38. `log-detector-definition` topic 1, definition, 1.8 min (ends at 55.45)
**The log detector averages on a log scale.**
Text: Take ln of each magnitude, average, then apply exp. / Magnitudes 1 and 4 give exp(ln(4) ÷ 2) = 2 m/s².
Labels: Log scale / Magnitude m/s²
Remember: The log detector reports magnitude in the original unit. A zero magnitude needs a positive floor.
Screen: Two teaching magnitudes on paired original and log rulers with a return arrow from the average. Moves: the two sample heights feed left one per beat and their numerical values travel down the paired scales.
Steps: [Text 1] The two readings enter the frame and project onto the log ruler, where their marks slide to their log positions. > [Text 2] The log positions converge on their midpoint and the exponential carries the result back to the original magnitude scale. > [Remember] Both sample heights run in again, and students see the transformed midpoint sets the returned value.
Data: synthetic: two assigned teaching magnitudes
Why here: The midpoint on the log ruler shows where the geometric mean comes from.
Talk: Use the numbers expressed in one unit and return the result in that unit. | ln of zero is undefined. Use a small positive floor before taking logs. | The result can depend on which floor you choose.

## 39. `magnitudes-on-record` topic 1, signal, 1.5 min (ends at 56.95)
**Equal RMS can give different mean magnitudes.**
Text: A smooth: MAV 1.71. B two impacts: MAV 1.00. C one-sided: MAV 1.50 m/s². / Each has RMS 2.00 m/s².
Labels: Absolute acceleration m/s² / Sample index
Remember: At the same RMS, a sparse impact record can have a lower MAV than a smoother record.
Screen: A, B and C magnitude plots from 0 to 4 m/s², indices 1–8, with matched windows and live MAV and RMS. Moves: all three records feed left one stem per beat as negative values fold up at entry.
Steps: [Text 1] The three different magnitude profiles fill their windows and drive distinct average heights, so students compare the MAV readouts. > [Text 2] The same profiles replay as their squared contributions accumulate, returning equal RMS on each completed frame. > [Remember] The streams keep advancing and both summaries recalculate from complete frames, so students see what each responds to.
Data: synthetic: shared A, B and C
Why here: Three records expose the information that a choice of magnitude summary retains.
Talk: The two impacts leave six zeros in B. | Those zeros pull down its MAV. | A squared calculation gives large readings more weight.

## 40. `why-robust` topic 1, why, 1.2 min (ends at 58.15)
**Why learn robust spread? Spikes can contaminate a noise estimate.**
Text: A neural-recording method used the median absolute filtered voltage divided by 0.6745. / It used five one-second chunks to estimate noise for detection. / A robust spread measure reduces the effect of spikes on the noise estimate.
Labels: Five chunks / Noise estimate / Schematic
Screen: Unscaled schematic filtered voltage strip divided into five chunks with a fixed method annotation. Moves: a sampling cursor travels left to right at an even display pace across the chunks.
Steps: [Text 1] The cursor sweeps through the unscaled strip beside the estimator, so students identify the voltage readings it summarises. > [Text 2] It crosses each of the five chunk boundaries in turn, so students see where the noise estimate draws its samples. > [Text 3] The cursor keeps advancing without an outcome marker, so students can focus on why the study used a median-based estimate.
Data: E16; estimator as reported; a full centred MAD and IQR are classroom links
Why here: The case puts a median-based number in its practical job of estimating typical background variation.
Talk: The method uses median absolute voltage after prior processing. | For our own definition we will subtract the median first. | Other preprocessing methods are covered in later parts. | Centred MAD and IQR are our classroom extensions of this median-based example.

## 41. `parcel-middle` topic 1, analogy, 1.3 min (ends at 59.45)
**An oversized parcel can leave the middle of the belt unchanged.**
Text: The middle band stays where it was.
Labels: Ordered parcels / Middle band
Remember: A measure tied to middle ranks can stay stable despite an extreme value.
Screen: A left-to-right belt feeds eight ordered parcels under a middle-band bracket. Moves: the belt carries one parcel per beat and the tallest parcel extends vertically as it passes.
Steps: [Text 1] The tallest parcel stretches upward near the end of the belt while the middle parcels pass beneath the same bracket, so students track what stays in the band. > [Remember] The belt makes another pass and the middle heights travel unchanged under the band, showing how the extreme can escape the summary.
Data: illustration
Why here: Parcel order maps to sorted values and the blue bracket to the middle half. The oversized parcel maps to a rare extreme.
Talk: The last parcel still ranks last after it grows. | This picture explains rank-based spread. | Raw samples can arrive in any order, unlike the sorted belt.

## 42. `mad-definition` topic 1, definition, 1.75 min (ends at 61.2)
**MAD is the median distance from the median.**
Text: For D, the median is 0 m/s². / The two middle distances are 1 and 2. MAD = 1.5 m/s².
Labels: Sample index / Distance from median
Remember: Large MAD means a wider typical distance from the median, in the signal’s unit.
Screen: D at ±2 m/s² above a lane of ordered absolute distances. Moves: D feeds left at one stem per beat and its distances slide from the filled window into rank.
Steps: [Text 1] D runs into a full frame and the median line settles where the signed stems split evenly. > [Text 2] Distances drop from the median line, slide into rank and send their middle pair into the average, which lands in the MAD readout. > [Remember] The D replay advances as each new complete frame recalculates the distance summary, so students see which part of the distribution counts.
Data: synthetic: shared D
Why here: The first median centres distance, the second chooses a typical distance. Animating both keeps them distinct.
Talk: MAD means median absolute deviation in this lecture. | For Gaussian data, multiply MAD by 1.4826 to estimate SD. | This scale can stay low even when a rare impact is real.

## 43. `iqr-definition` topic 1, definition, 1.8 min (ends at 63)
**IQR spans the middle half of the ordered values.**
Text: IQR = Q₃ − Q₁. Q₁ and Q₃ are the 25% and 75% points. / D: 1.25 − (−1.25) = 2.5 m/s².
Labels: Lower quartile / Upper quartile
Remember: IQR uses two quartiles and says little about values far outside them.
Screen: D sorted on ranks 1–8 and heights −2 to 2 m/s², below its running window. Moves: samples feed left at one per beat and ranked copies travel horizontally into order.
Steps: [Text 1] Each stem copies down into the ordered row and the two quartile pointers slide to their rank fractions, so students locate the middle half. > [Text 2] Interpolated heights travel into the subtraction and the result returns to the bracket between them. > [Remember] On replay the copies sort again and the bracket follows the updated quartile positions, showing which spread is measured.
Data: synthetic: shared D with linear quartiles
Why here: The worked interpolation fixes the convention and the interval arrow shows which part of the record it describes.
Talk: You know IQR from Part 4. Here we calculate it for the window. | We use linear quartiles at ranks one plus seven times the fraction. | Different software conventions may give different small-sample quartiles.

## 44. `robust-before-after` topic 1, before_after, 1.85 min (ends at 64.85)
**One large sample can leave both robust spreads unchanged.**
Text: D with sample 7 raised to 20: MAD 1.5, IQR 2.5 m/s², both unchanged. / RMS rises from 1.58 to 7.21 m/s². SD rises from 1.58 to 6.85 m/s².
Labels: Sample index / Acceleration m/s²
Remember: Stable MAD and IQR tell us about typical spread. They can hide a rare real impact.
Screen: Original and edited D on matched −2 to 20 m/s² axes, with eight-sample brackets and four live summaries. Moves: the two streams feed left at one stem per beat while the edited seventh grows to 20.
Steps: [Text 1] Both windows fill and the rising seventh stem leaves the ranked middle positions intact, so MAD and IQR settle at the same values. > [Text 2] As the spike feeds through again, its square expands and pulls both RMS and SD upwards on the full frame. > [Remember] Both streams keep advancing while the robust bracket and squared summaries track the complete frames, showing their different responses.
Data: synthetic: shared D and one-sample spike
Why here: The matched plots connect the change in just one sample to the coexistence of stable and sensitive measures.
Talk: A robust measure helps when a glitch is not representative of background. | A real impact can also sit outside the middle ranks. | The changed sample is the place to inspect before interpreting the numbers.

## 45. `rare-event-limit` topic 1, limits, 1.25 min (ends at 66.1)
**Typical spread cannot settle the cause of a large reading.**
Text: Keep the sample and inspect its neighbours before choosing a treatment.
Labels: Unusual reading / Nearby samples
Remember: A robust summary should be paired with the original trace when rare events matter.
Screen: Edited D with a highlighted stem, neighbouring samples and an eight-sample trailing bracket. Moves: the waveform scrolls evenly left while a second cursor replays the local neighbourhood from left to right.
Steps: [Text 1] The tall stem enters the bracket at the right with its two neighbours beside it and all three travel left together, so students compare the exceptional reading with the samples just before and after it. > [Remember] The local cursor retraces the rise and fall while the full stream replays, so students see what typical spread leaves undecided.
Data: synthetic: local crop of edited D, context placeholders
Why here: The topic closes by separating description from diagnosis before students interpret large peaks.
Talk: The large sample might be a genuine strike. | A cable or logger event might also explain it. | The next topic compares that peak with the level of its own record.

## 46. `peaks-outline` topic 2, outline, 1 min (ends at 67.1)
**Peaks and level**
Text: Compare the largest excursion with a stated level. Look for a measurement ceiling.
Screen: Eight-card road map, current peak-bar card bold. Earlier card full opacity, later cards with all elements at 40%.
Steps: Extend the peak arrow above the level line inside the current card.
Data: illustration
Why here: The outline pairs a ratio with the first reason that ratio can mislead.
Talk: We already have peak and RMS. | Now compare them within the same record. | Then check that the instrument could see the peak.

## 47. `why-crest` topic 2, why, 1.15 min (ends at 68.25)
**Why learn crest factor? A bearing’s peak can grow faster than its level.**
Text: A laboratory study of 11 bearings used peak divided by RMS as a bearing sign. / It may fall in late damage. / Crest factor helps distinguish a tall peak from a generally stronger vibration.
Labels: Laboratory study / 11 bearings / Schematic
Screen: Schematic bearing cross-section with the reported laboratory scope beside it. Moves: the shaft rotates clockwise steadily and the cage carries eight balls more slowly around it.
Steps: [Text 1] The inner race turns as its balls roll past the fixed housing so students locate the rotating part whose vibration is summarised. > [Text 2] The cage keeps revolving at the same pace as students read the reported possibility of a late fall. > [Text 3] The shaft and cage continue together while the report comparison stays fixed, helping students connect the ratio with peak prominence.
Data: E4; lab use and reported caveat
Why here: The study shows the peak-to-level comparison is used in practice without making its change a universal diagnosis.
Talk: The peak is absolute magnitude here. | The paper reports a tendency with deterioration and a possible later fall. | Our next two windows hold the level fixed.

## 48. `group-height` topic 2, analogy, 1.15 min (ends at 69.4)
**The tallest person can stand out by different amounts.**
Text: Two groups share the same reference height.
Labels: Reference mark / Tallest head
Remember: Crest factor asks how large the biggest magnitude is relative to RMS.
Screen: Two walking groups pass the same horizontal height guide. Moves: both groups walk left to right at the same pace while their head heights bob gently with each stride.
Steps: [Text 1] The groups walk under the same reference as their tallest heads clear it by different amounts, so students see the role of the shared baseline. > [Remember] Their next strides carry the groups past a second sightline, so students compare each maximum against the same height.
Data: illustration
Why here: Tallest head maps to absolute peak, reference height to a magnitude summary and the two labels to comparison scales.
Talk: Relative height is the picture of the ratio. | The reference is drawn here. In a record we calculate it. | A person’s height is positive. Samples need magnitudes first.

## 49. `crest-definition` topic 2, definition, 1.9 min (ends at 71.3)
**Crest factor divides absolute peak by RMS.**
Text: A: 2.83 ÷ 2.00 = 1.41. B: 4.00 ÷ 2.00 = 2.00. / The ratio has no unit.
Labels: Peak / RMS
Remember: High crest factor means a large peak relative to this record’s RMS.
Screen: A and B on ±4 m/s², with eight-sample frames and a ratio beneath each. Moves: A’s marked shaft completes one clockwise rotation per eight display beats as both records feed left one stem per beat.
Steps: [Text 1] A and B fill together and their maxima and RMS values travel into separate fractions, so students see the different numerators. > [Text 2] Each quotient travels back beside the full window while the recorder starts a new pass, showing the acceleration units cancel. > [Remember] Their guides rise again during replay so students see a larger relative peak even when RMS matches.
Data: synthetic: shared A and B, values rounded after calculation
Why here: Fixed denominators show why B’s relatively isolated peaks increase the result.
Talk: Remove offset before this comparison of vibration swing sizes. | Use nonzero RMS. An all-zero trace has an undefined ratio. | One isolated sample can determine the numerator. | The ratio is undefined for an all-zero window. Remove an offset before comparing oscillations.

## 50. `crest-signal` topic 2, signal, 1.45 min (ends at 72.75)
**The same crest factor can conceal different sample patterns.**
Text: B and C both have a 4.00 m/s² absolute peak and 2.00 m/s² RMS. / Both crest factors are 2.00.
Labels: B two impacts / C one-sided / Sample index / Acceleration m/s²
Remember: Crest factor hides differences in timing and distribution when peak and RMS match.
Screen: B and C on matching ±4 m/s² scales beside live complete-window peak, RMS and ratio. Moves: the two records feed left one stem per beat while the pattern cursor travels right through the saved frames.
Steps: [Text 1] The streams fill with different patterns and their peak and RMS guides align at the completed windows. > [Text 2] The matched guide values flow into both fractions and return equal ratios while the cursors cross their different shapes. > [Remember] The records replay together so students can see the ratio preserve neither polarity distribution nor order.
Data: synthetic: shared B and C
Why here: The equality shows exactly what this ratio omits before introducing other choices of denominator.
Talk: Both share their peak magnitude and level. | C has several intermediate swings that B lacks. | Another ratio can emphasise that difference.

## 51. `why-other-ratios` topic 2, why, 1.2 min (ends at 73.95)
**Why learn other ratios? One motor study compared their responses.**
Text: For the motors tested, shape factor reacted least to stray impulses. / It was 1.25–1.27 in a healthy motor and over 1.3 in the critical state. / Compare ratios because they respond differently to stray impulses.
Labels: Ultrasound study / Healthy / Critical / Schematic
Screen: Schematic running motor beside fixed ultrasound-study comparisons. Moves: its shaft and cooling fan rotate clockwise at a constant illustrative pace.
Steps: [Text 1] The fan turns as the shaft passes the same reference point, so students identify the motor whose ratios were compared. > [Text 2] The rotor keeps turning evenly as students read the two reported conditions beside it. > [Text 3] The shaft completes another turn against the unchanged report markers, so students see why ratio choice matters for stray impulses.
Data: E33; ultrasound study, changes specific to tested motors
Why here: A real comparison motivates changing the reference in a ratio without treating the reported values as alarm thresholds.
Talk: The paper discusses all four ratios. | These are measured ultrasound features for the study motors. | The authors caution against one limit for every motor.

## 52. `shape-definition` topic 2, definition, 1.4 min (ends at 75.35)
**Shape factor divides RMS by mean absolute value.**
Text: For B, 2.00 ÷ 1.00 = 2.00. / Both inputs describe level.
Labels: RMS / MAV
Remember: Shape factor compares two level summaries that weight large magnitudes differently.
Screen: B on ±4 m/s² with a trailing eight-sample frame and RMS and MAV rulers. Moves: B feeds left one stem per beat and the two level guides expand after the full frame arrives.
Steps: [Text 1] The complete frame sends RMS and MAV from the two guides into the fraction, and the quotient returns beside B. > [Text 2] B runs again while both level guides follow their separate calculations, so students see why this ratio uses two summaries. > [Remember] The guides resolve to different heights after the replay fills, showing the source of the unitless ratio.
Data: synthetic: shared B
Why here: Students first change both quantities in a known ratio without introducing a new waveform.
Talk: RMS reflects squared magnitudes. | MAV reflects ordinary magnitudes. | The distance between them can be wide for brief large swings.

## 53. `impulse-definition` topic 2, definition, 1.4 min (ends at 76.75)
**Impulse factor divides absolute peak by mean absolute value.**
Text: For B, 4.00 ÷ 1.00 = 4.00.
Labels: Peak / MAV
Remember: A high unitless impulse factor means the largest magnitude is large relative to the average magnitude.
Screen: B on ±4 m/s² with an amber maximum guide and blue mean magnitude guide. Moves: the stream advances left at one stem per beat and the guides update for completed eight-sample frames.
Steps: [Text 1] The two large stems enter and, once the frame fills, the amber peak and blue average travel to the fraction and send the ratio back beside B. > [Remember] The peaks sweep through again and the average follows the complete frame, so students see the ratio grows when a large peak has a low average magnitude.
Data: synthetic: shared B
Why here: The denominator replacement shows how zeros can lower the reference for a peak.
Talk: The peak is the same one used in crest factor. | The denominator is now MAV. | A small denominator can make the peak look more exceptional.

## 54. `clearance-definition` topic 2, definition, 1.8 min (ends at 78.55)
**Clearance factor uses a smaller reference for sparse impacts.**
Text: Reference = square of the mean of √magnitudes. / B: two roots of 2, six zeros. Reference = (4 ÷ 8)² = 0.25 m/s². / Clearance factor = 4 ÷ 0.25 = 16.0.
Labels: Eight roots / Absolute peak
Remember: High clearance factor means a large peak relative to a reference sensitive to small readings.
Screen: B feeds an eight-position window above a row of square-root lengths, an area square and an absolute peak guide. Moves: B advances left at one stem per beat while the root lengths flow down from their magnitudes.
Steps: [Text 1] The stems advance under the frame and each magnitude projects to a root length, so students see which quantity is averaged before squaring. > [Text 2] After all eight arrive, the two nonzero lengths join and their average grows the area square, so students see the smaller reference. > [Text 3] The peak and area travel into the fraction and the returned ratio lands beside B while the stream restarts. > [Remember] B sweeps through the frame again and zeros leave empty root positions, showing why sparse peaks drive a high ratio.
Data: synthetic: shared B
Why here: The motion fixes the order of operations and makes the unusually small denominator concrete.
Talk: Take each square root first. | Square the average after dividing by eight. | All these ratios need a nonzero denominator.

## 55. `ratios-signal` topic 2, signal, 1.65 min (ends at 80.2)
**The denominator changes how strongly the ratios separate records.**
Text: A / B / C: shape 1.17 / 2.00 / 1.33. / Impulse 1.66 / 4.00 / 2.67. / Clearance 2.22 / 16.0 / 4.37.
Labels: Smooth A / Two impacts B / One-sided C / Acceleration m/s²
Remember: Ratios with different denominators answer different peak or level questions even on the same samples.
Screen: Aligned A, B and C on ±4 m/s² with three pairs of ratio guides under each eight-sample window. Moves: the records feed left one sample per beat and the marked shaft synchronised with A circles clockwise once per A cycle.
Steps: [Text 1] All three frames fill, sending RMS and MAV into the shape readouts, so students see the denominator response. > [Text 2] As the records replay, the peak guides send different numerators into the impulse readouts. > [Text 3] Another completed sweep sends the square-root lengths through the clearance calculation, so students see B separate farther. > [Remember] The streams advance side by side with all ratios updating after each full frame, showing how one record can stand out by different amounts.
Data: synthetic: shared A, B and C
Why here: Three ratios on the same records let students judge the effect of replacing the reference.
Talk: A’s calculations use exact ±2√2 for the rounded plotted peaks. | B’s six zeros lower its references. | The largest spread in these examples does not make clearance a universal winner.

## 56. `why-clipping` topic 2, why, 1.2 min (ends at 81.4)
**Why learn clipping? Two sensors saw the Anchorage quake differently.**
Text: At station RC01 in the 2018 magnitude 7.1 quake, the broadband sensor clipped. / The co-located strong-motion sensor recorded on scale. / Recognise clipping before trusting a measured peak.
Labels: Broadband sensor / Strong-motion sensor / Schematic
Screen: Station RC01 schematic with both instruments on the same slab and fixed report outcomes. Moves: a side-on ground-motion illustration oscillates gently around its midpoint at a steady display pace.
Steps: [Text 1] The same schematic slab carries both instruments back and forth, so students locate the clipped sensor in the report. > [Text 2] Both instruments ride the same continuing slab motion as students read the different reported coverage. > [Text 3] The slab oscillates again while the two fixed outcomes stay in view, so students see why range matters before comparing peaks.
Data: E38; station report, no crest ratio supplied
Why here: A shared site isolates instrument range as the real issue students need to watch for.
Talk: These were two devices at the same site. | The report compares whether they stayed on scale. | Its connection to crest factor is our teaching calculation. | Connecting clipped peaks with crest factor is our teaching link. The station report gives no crest factor.

## 57. `doorway-limit` topic 2, analogy, 1.05 min (ends at 82.45)
**A low doorway hides the tops of tall hats.**
Text: Several heights leave the same mark at the top.
Labels: Doorway / Hidden height
Remember: Once a sample reaches a sensor boundary, larger true amplitudes can have the same recorded value.
Screen: Three striped hats roll under a low gauge beam that occludes the part above the opening. Moves: the hats advance left to right at a steady belt speed while the beam stays fixed.
Steps: [Text 1] Different hats roll under the beam and the tallest parts pass behind it, so students see unequal heights produce the same visible top. > [Remember] The hats emerge beyond the beam at their full heights, so students distinguish the true dimensions from what the opening let them observe.
Data: illustration
Why here: Beam sets the measurement ceiling and each tall hat stands for a sample. Occlusion illustrates lost magnitude, not physical deformation.
Talk: The beam is fixed while the hats vary. | Once both exceed it, the visible heights tie. | Actual devices can have a lower measurement boundary too.

## 58. `clipping-definition` topic 2, definition, 1.7 min (ends at 84.15)
**Clipping replaces readings above or below a rail with that rail.**
Text: With rails ±6 m/s²: −8, 2, 9 become −6, 2, 6 m/s².
Labels: Upper rail +6 / Lower rail −6
Remember: Clipping preserves samples inside the measurement range and loses amplitude beyond either rail.
Screen: Three stems on ±10 m/s², rails at ±6 and a second aligned output strip. Moves: samples feed left one per beat and the outgoing tips bend to the nearest rail only when outside their range.
Steps: The negative stem enters and its tip travels back to the lower rail as students follow the clamp. > [Text 1] The middle stem passes unchanged and the positive stem retracts to the upper rail, so students see each input map to its output. > [Remember] The three stems feed past the rails again, showing many possible input amplitudes can share the same output.
Data: synthetic: three invented teaching readings
Why here: Two rails and one untouched sample show which samples are altered and which are preserved.
Talk: You know clipping from Part 4. Here we apply it inside a feature window. | A rail is the allowed recording boundary. | Looking only at the capped heights cannot recover the missing part.

## 59. `motor-clipping` topic 2, before_after, 2.2 min (ends at 86.35)
**At a fixed sensor rail, strong impacts can look mild.**
Text: Before: RMS 4.37 m/s², crest factor 9.0. / At ±6 m/s²: RMS 2.36 m/s², crest factor 2.5.
Labels: Before / After / Acceleration m/s² / Time in s
Remember: A falling crest factor can result from a measurement ceiling. Check for repeated samples at a rail.
Screen: Synchronised strong simulated motor and capped copy on 0–1 s and ±40 m/s², with matched impact insets. Eight-ball bearing shows a fixed notch at six o’clock. Moves: slowed 30 times, the shaft turns clockwise about once in two seconds, the cage at 0.42 shaft speed and the recorder scrolls left in sample lockstep.
Steps: [Text 1] At sample 50 a cage ball crosses the six-o’clock notch and starts a ring-down on both traces, with the true side reaching full height as its window fills. > [Text 2] After 200 more samples the next ball crosses the notch and the capped tips hit the rails, so students connect the lower full-record RMS and crest factor with lost peak height. > [Remember] The paired traces continue left in synchrony as the cage delivers another pass, so students see why the capped recording still represents strong impacts.
Data: synthetic: shared seeded strong-impact simulation before and after ±6 cap
Why here: Aligned views let students see a lower feature value arise through measurement loss.
Talk: Both the level and ratio fall in this example. | A ratio can behave differently on other records because its denominator also changes. | Later compare the fourth-moment result as well.

## 60. `peak-diagnosis-limit` topic 2, limits, 1.2 min (ends at 87.55)
**A flat top asks for an instrument check first.**
Text: Compare raw samples with both stated rails before ranking the bearing condition.
Labels: Rail metadata / Repeated limit values
Remember: Verify the measurement range before treating a low ratio as evidence of mild impacts.
Screen: Short capped motor inset, both rails and a range annotation. Moves: a bright cursor progresses right at a slow constant replay rate across repeated capped excursions.
Steps: [Text 1] The cursor moves onto repeated rail hits and leaves them at the same height, so students compare the exact values with the stated range. > [Remember] It traverses the other rail as the inset replays, so students see how matching the range changes their next check.
Data: synthetic: same capped motor inset and simulated rail metadata
Why here: The decision step transfers the visual clue to verification against the listed range.
Talk: Finite resolution can give ties away from rails. | A rail match across a flattened impact makes saturation plausible. | Look at distribution shape after you have checked the recorder.

## 61. `distribution-outline` topic 3, outline, 1 min (ends at 88.55)
**Shape of readings**
Text: Separate direction from extreme size. Keep the recording length with the result.
Screen: Blue outline on the tilted-stack card. Covered cards and current stay fully opaque, later cards at 40% including their drawings.
Steps: Tilt the silhouette of the stack and pull its two end bins forward.
Data: illustration
Why here: The two shape questions are introduced before students see powers of three and four.
Talk: Start by counting which readings recur. | One measure keeps the direction of extreme values. | The other compares the strength of extremes with the spread.

## 62. `why-skew` topic 3, why, 1.05 min (ends at 89.6)
**Why learn skewness? Equal roughness can hide a different surface.**
Text: A steel-surface study distinguished profiles with equal average and RMS roughness using skewness. / Lower friction was a tendency in the tests. / Skewness helps distinguish which side has the longer tail.
Labels: Equal roughness / Different shape / Schematic
Screen: Two schematic steel coupons beneath traversing probe tips, with fixed study findings. Moves: the tips travel left to right at constant scanning speed over the coupon surfaces.
Steps: [Text 1] The tips move along the two coupons, so students see that a profile is sampled over distance. > [Text 2] Both probes continue across their surfaces as the friction tendency is read from the report. > [Text 3] The tips make another pass, so students connect skewness to the direction of the roughness beyond its overall size.
Data: E34; steel profiles measured over distance
Why here: The case needs a signed shape descriptor because two usual roughness summaries agree.
Talk: This is a series over distance, not time. | The friction link is a tendency, not a universal rule. | The shape calculation also applies to time-domain readings.

## 63. `seesaw-tail` topic 3, analogy, 1.15 min (ends at 90.75)
**One far-right bag can outweigh several near-left bags.**
Text: The direction depends on the long reach.
Labels: Near-left bags / Far-right bag
Remember: Skewness is sensitive to long departures on one side even when most readings are on the other.
Screen: Equal bags on a beam with a fixed fulcrum and a track extending farther to the right. Moves: the outer bag slides right at a steady rate and the beam pivots down on that side.
Steps: [Text 1] The far bag slides away from the pivot until the beam tips right, so students see why distance can outweigh count. > [Remember] The bag slides inward and the beam rises back, so students see how changing the directional reach reverses the tendency.
Data: illustration
Why here: The slots stand for signed departures, bags for counts and the lever direction for shape. The real statistic uses cubed distances.
Talk: A bag farther away matters more to the picture. | A real seesaw uses ordinary torque, not a cube. | We next make a picture of counts at different amplitudes.

## 64. `histogram-definition` topic 3, definition, 1.55 min (ends at 92.3)
**A histogram counts samples within value intervals.**
Text: B: six zeros and one sample at each of −4 and +4 m/s².
Labels: Acceleration m/s² / Sample count
Remember: A histogram keeps counts by amplitude interval and discards the order in which samples were recorded.
Screen: B on indices 1–8 over value bins centred at −4, 0 and +4 m/s² and count scale 0–6. Moves: stems feed left one per beat as sample copies fall into the bins from the trailing frame.
Steps: The first sample copy drops into its value interval and raises the bin by one, so students see what the count represents. > [Text 1] The remaining seven copies fall into their bins as B completes the window, so students see how zeros and extremes separate. > [Remember] The next replay feeds a new complete frame and bars update when copies enter and leave, so students see what the histogram retains.
Data: synthetic: shared B grouped using bins centred at sample values
Why here: The travel from time positions to amplitude bins makes the loss of order explicit.
Talk: Horizontal position now means amplitude. | The vertical axis counts samples. | Choose bin width before comparing distributions.

## 65. `skew-definition` topic 3, definition, 1.9 min (ends at 94.2)
**Skewness uses signed cubes to reveal directional asymmetry.**
Text: Skewness = mean of ((sample − mean) ÷ SD)³. / C: signed cubes sum to 6 after standardising. 6 ÷ 8 = +0.75.
Labels: Standardised departure / Signed cube
Remember: Positive skewness indicates stronger positive cubic departures. Zero does not prove symmetry.
Screen: C above its signed standardised cube lane and eight-sample bracket. Moves: C feeds left one stem per beat and the signed cube contributions rise or fall away from zero.
Steps: [Text 1] The C frame fills and each departure scales by SD before its signed cube grows, so students see the sign survive. > [Text 2] The signed contributions converge into the sum after the eighth arrival, then the average returns beside its window. > [Remember] The trace replays with the largest positive contribution stretching above the negative cubes, linking the positive value to the tail.
Data: synthetic: shared C; population SD and raw third standardised moment
Why here: The differing cube sizes show why a long positive departure matters more than three smaller negative ones.
Talk: C has mean zero. A nonzero mean must be subtracted first. | The negative cubes keep their minus sign. | A flat record has zero SD, so this ratio is undefined.

## 66. `skewness-signal` topic 3, signal, 1.8 min (ends at 96)
**The same level can accompany a longer positive tail.**
Text: A and B: skewness 0. C: +0.75. / Clipping only B’s negative swing gives positive skewness here.
Labels: A smooth / B two impacts / C one-sided / Acceleration m/s²
Remember: Read skewness alongside polarity, clipping and the original waveform.
Screen: Aligned A, B and C traces and histograms on −5 to 5 m/s² and counts 0–8. Moves: samples feed left at one per beat and copies travel into value bins on each replay.
Steps: [Text 1] The three complete windows feed their bins and the guides respond to the signed wings, so students compare A and B with the positive skew of C. > [Text 2] In the clamped replay B’s negative tip retracts to −2 as it enters, moving its copy inward and tilting the readout positive. > [Remember] B cycles through the selected mode while the distribution updates, so students see how an instrument can create asymmetry.
Slider: B mode buttons: original or negative rail at −2 m/s²; start original
Data: synthetic: shared A, B, C and one-sided cap on B
Why here: A tail can reflect contact direction or asymmetric range loss, so the sign itself does not diagnose the mechanism.
Talk: A, B and C all had RMS 2.00 before any change. | C shows directional imbalance even without clipping. | B starts symmetric. Capping its negative swing removes the balance and generates positive skewness. | Inspect the trace and instrument limits before assigning a mechanical cause.

## 67. `why-kurtosis` topic 3, why, 1.3 min (ends at 97.3)
**Why learn kurtosis? A satellite uses it to flag interference.**
Text: SMAP uses kurtosis to flag interference in radio measurements. / Natural emission has Gaussian reference K = 3. Interference can move K either way. / Kurtosis can help flag a departure from the expected radio distribution.
Labels: Below 3 / Gaussian 3 / Above 3 / Schematic
Screen: SMAP schematic beside fixed K = 3 reference and reported possible directions. Moves: its antenna rotates at a steady schematic rate while radio-wave fronts travel toward it.
Steps: [Text 1] Wave fronts approach the spinning antenna, so students identify the radio measurements used in the method. > [Text 2] The antenna keeps scanning past incoming fronts while students compare both possible departures from the fixed Gaussian reference. > [Text 3] More fronts travel through the scene as the antenna turns, helping students connect the use of kurtosis to distribution shape.
Data: E55; method and limitation from SMAP study
Why here: The two directions prevent students from treating high values as the only possible interference clue.
Talk: The application is soil-moisture sensing through radio measurements. | Some narrow-band interference can still have a value near three. | Now we see why large departures can carry more weight.

## 68. `swell-and-hammer` topic 3, analogy, 1.15 min (ends at 98.45)
**An occasional hammer hit can dominate a strong-response display.**
Text: Many small pushes leave small marks. A few hits leave large marks.
Labels: Small pushes / Large hits
Remember: Kurtosis gives rare large departures much more weight than small departures.
Screen: Shore rollers press a compliant marker at left, hammer falls onto a separate pad at right. Moves: swells travel shoreward evenly while the hammer falls quickly and rises slowly between hits.
Steps: [Text 1] The swells advance in repeated shallow pushes as a hammer drops and drives the other marker much deeper, so students compare frequent small and rare large inputs. > [Remember] The hammer lifts while swells keep arriving, so students notice how one large displacement still dominates the mark pattern.
Data: illustration
Why here: Gentle pushes and hammer hits map to departures of different size, and depth stands for strong weighting. The lanes do not calculate the actual statistic.
Talk: The large hits dominate this marks picture. | A real statistic also divides by a spread scale. | Its value cannot tell us what struck the machine.

## 69. `kurtosis-definition` topic 3, definition, 2.05 min (ends at 100.5)
**Kurtosis averages fourth powers of standardised departures.**
Text: K = mean of ((sample − mean) ÷ SD)⁴. / B: two fourth powers of 16 and six zeros. K = 32 ÷ 8 = 4.00. / Gaussian reference: K = 3.
Labels: Fourth power / Eight samples
Remember: Raw kurtosis equals 3 for a Gaussian distribution and depends strongly on large standardised departures.
Screen: B on ±4 m/s² over a power ruler 0–16 and live eight-sample frame. Moves: stems feed left at one per beat while standardised magnitudes lift upward in fourth-power bars.
Steps: [Text 1] B fills and each stem scales by SD and raises its fourth-power contribution, so opposite signs lift equally. > [Text 2] The bars feed the sum after the eighth stem and the mean lands beside the completed frame. > [Text 3] B replays past a fixed Gaussian reference, so students see where its completed result sits relative to three. > [Remember] The next two peaks lift equal tall bars again, so students see what dominates the average.
Data: synthetic: shared B, population raw kurtosis; Gaussian reference is theoretical
Why here: An even power erases the sign while steeply increasing the influence of large departures.
Talk: We use raw K. Excess = K − 3. | Papers mix the two forms, so check which they report. | Zero SD leaves K undefined. | Raw K is used here. Excess kurtosis equals K minus 3.

## 70. `kurtosis-signal` topic 3, signal, 1.75 min (ends at 102.25)
**Equal RMS still leaves three different kurtosis values.**
Text: A / B / C: K = 1.50 / 4.00 / 2.50. / Same exposure level, different hearing outcomes in the opening study.
Labels: A smooth / B two impacts / C one-sided / Schematic study link
Remember: Kurtosis can distinguish records with the same RMS, but a high value cannot identify the source.
Screen: A, B and C on identical ±4 m/s² scales, each with an eight-sample bracket. The study comparison sits below the toy traces. Moves: the shaft beside A turns clockwise once per eight display beats while A, B and C sample fronts advance at the same cadence.
Steps: [Text 1] Three distinct amplitude patterns advance into full frames and produce different kurtosis, so students see equal RMS leaves a shape difference. > [Text 2] A and B replay with their level guides aligned as the separate study finding is read, so students see the classroom link to equal-level noise. > [Remember] The three traces continue feeding through their frames, keeping the synthetic comparison and the study association distinct.
Data: synthetic: shared A, B, C; E51 separately summarised
Why here: This returns to the opening decision without passing teaching traces off as factory measurements.
Talk: Equal level alone missed the higher prevalence in complex noise. | Adding kurtosis improved R² from 0.350 to 0.386 in that study. | The reasonable choice is to retain evidence of impacts when assessing the exposure. | The association is not proof of cause.

## 71. `why-one-spike` topic 3, why, 1.2 min (ends at 103.45)
**Why learn about one spike? One added artifact changed beat summaries.**
Text: In 4-minute records, one added artifact raised RMSSD 413% lying and 269% standing. / SDNN rose 54% and 47%, respectively. / One suspect sample can distort a window summary.
Labels: Lying / Standing / Researcher-added artifact / Schematic
Screen: Schematic heart beside fixed reported percentage comparisons for two postures. Moves: the heart contracts and relaxes at a steady illustrative pace while an unscaled cursor sweeps right.
Steps: [Text 1] The heart keeps beating under the unscaled cursor, so students recognise the record type as they read the results for RMSSD. > [Text 2] The cursor continues at the same pace while students compare the separately reported SDNN changes. > [Text 3] Contractions continue beneath the advancing cursor, so students see why the supplied artifact must be considered when reading summaries.
Data: E56; experimental addition, not a naturally occurring beat
Why here: One manipulation can inflate more than one statistic, which matters for interpreting a pattern.
Talk: RMSSD is the RMS of differences between neighbouring beat intervals. | SDNN describes the spread of the intervals themselves. | The authors inserted the artifact, so the comparison is deliberate.

## 72. `one-heavy-item` topic 3, analogy, 1.1 min (ends at 104.55)
**One heavy suitcase can pull the balance down.**
Text: The other luggage stays the same.
Labels: One heavy bag / Unchanged bags
Remember: One unusual reading can push several summaries above their previous levels.
Screen: Eight suitcases arrive on a conveyor above a mechanical scale. Moves: bags roll onto the scale one per beat and its spring compresses farther under the heavier bag.
Steps: [Text 1] The first bags compress the spring gradually, then a heavier seventh bag drives it lower, so students see which item changed. > [Remember] The heavy bag rolls off in the comparison replay while its neighbours continue, showing how one item drives the difference.
Data: illustration
Why here: Bags are samples, the swap is one unusual reading and the pointer represents sensitivity. Machine data use more than a linear weight total.
Talk: A large movement in one gauge need not mean all inputs moved. | This balance uses weight directly. | The signal comparison uses peak and fourth-power measures.

## 73. `outlier-definition` topic 3, definition, 1.55 min (ends at 106.1)
**An outlier is unusual relative to the other readings or context.**
Text: D: 20 m/s² replaces one +2 m/s² sample. / A practical flag could be a value outside the expected ±2 m/s² range here.
Labels: Sample index / Acceleration m/s² / Expected range
Remember: An outlier flag names an unusual value. Inspect its context before treating it as a glitch.
Screen: D and its edited replay on −2 to 20 m/s², with an expected ±2 band and open flag. Moves: samples feed left one per beat and the seventh stem rises above its original height in the edited replay.
Steps: Calm stems feed through the expected band as students locate the neighbourhood that supplies context. > [Text 1] The seventh stem rises from two to twenty as it passes the recorder front, so students identify the exceptional reading. > [Text 2] The tall stem sweeps across the band boundary and the open marker follows it, so students see how the example range supplies a flag. > [Remember] Its neighbours keep advancing alongside it, so students see why the flag still needs context.
Data: synthetic: shared D and teaching flag based on its original range
Why here: The open ring teaches an outlier as a candidate for interpretation, with a stated comparison rule.
Talk: You know outliers from Part 4. The context here is a feature window. | Our range is the known teaching baseline, not a universal detector. | A real machine strike may be the very event you want.

## 74. `single-glitch-signal` topic 3, before_after, 2 min (ends at 108.1)
**One glitch can resemble an early fault in summary numbers.**
Text: Healthy: RMS 1.81, K 2.97, crest factor 3.5. / One glitch: RMS 1.83, K 6.3, crest factor 13.7. / Early fault: 2.28, 8.3, 7.2.
Labels: Healthy / One glitch / Early fault / RMS in m/s²
Remember: When K and crest factor rise together, the waveform can help separate recurring impacts from one suspect point.
Screen: Three aligned 1 s windows at 10 kHz on ±26 m/s², with healthy, one-glitch and early-fault eight-ball bearings above. Moves: slowed 30 times, shafts turn clockwise about once per two seconds and cages turn at 0.42 shaft speed as the three trace fronts advance in sample lockstep.
Steps: [Text 1] The healthy shaft rolls through the unnotched race as its normal record fills the first frame, so students read the baseline result. > [Text 2] The unnotched glitch replay advances through index 5000 and sends one exceptional reading past the cursor, so students see the summary rise once the window fills. > [Text 3] The third cage rolls balls over the fixed six-o’clock notch every 0.6 display seconds, with each pass starting the ring-down shown at that instant. > [Remember] The traces replay together as the two unnotched bearings keep turning, so students compare one isolated spike with repeating mechanical pulses.
Data: synthetic: shared motor records, with one deliberately injected glitch
Why here: Numbers and aligned traces together show how the same direction of change can arise from distinct events.
Talk: Both K and crest factor rise sharply for the one glitch. | The repeated ring-downs in the simulated fault contrast with the one changed sample. | Real waveforms can be ambiguous. Use continuity, repeated records and sensor context.

## 75. `why-length` topic 3, why, 1.15 min (ends at 109.25)
**Why learn window length? A short heartbeat record agreed less well.**
Text: Against 4–5 min, SDNN agreement was r ≈ 0.76 at 10 s and r = 0.956 at 120 s. / A longer window can give a steadier estimate of beat-interval spread.
Labels: 10 s / 120 s / 4–5 min reference / Schematic
Screen: Schematic heart beneath the study’s fixed duration and agreement references. Moves: the heart contracts in an even illustrative rhythm while a cursor sweeps left to right along an unscaled observation strip.
Steps: [Text 1] Heartbeats continue as the unscaled cursor travels, so students place the reported comparisons in their recording context. > [Text 2] The cursor continues through the strip as successive beats accumulate, so students connect window length to the reliability of the summary.
Data: E2; 3,387 adults, values for SDNN
Why here: Students see that changing a window can change a feature’s suitability even before the calculation changes.
Talk: This study involved 3,387 adults. | SDNN is the spread of normal beat intervals. | Agreement is for this particular statistic against the longer reference.

## 76. `window-size-picture` topic 3, analogy, 1.1 min (ends at 110.35)
**A fixed mark occupies more of a smaller frame.**
Text: The mark itself stays the same size.
Labels: Wide view / Narrow view
Remember: When the same event stays inside a shorter window, it can contribute more to a summary.
Screen: An amber stamp on a page beneath an adjustable four-sided frame. Moves: all four frame edges slide inward at equal speed towards the stationary stamp.
Steps: [Text 1] The edges contract as the same stamp fills more of the view, so students compare its size with the area selected. > [Remember] The frame grows out again and the visible surroundings increase, so students see how much context the wide frame includes.
Data: illustration
Why here: The stamp maps to the same event and each frame to a candidate sample selection. Area represents share, without modelling signal statistics.
Talk: The stamp cannot grow because the frame shrinks. | The surrounding paper represents the extra background readings. | The real feature also recomputes its spread from the new selection.

## 77. `length-definition` topic 3, definition, 1.45 min (ends at 111.8)
**Window duration is sample count divided by sample rate.**
Text: At 10 kHz, 10,000 samples cover 1 s. A 1,000-sample window covers 0.1 s. / One glitch contributes 1/10,000 or 1/1,000 of the samples.
Labels: Same centre sample / Duration s
Remember: To compare trends fairly, use the same window duration and sampling rate or document their changes.
Screen: Shared glitch trace on 0–1 s with nested brackets, inner span 0.45–0.55 s. Moves: the record scrolls left at a steady slowed replay rate while the bracket edges converge on the central glitch.
Steps: The waveform feeds into the outer frame so students see where the shorter span sits within the longer one. > [Text 1] The two spans complete and send their sample counts into divisions by the shared sample rate, then duration labels return to the ruler. > [Text 2] The glitch travels past both aligned windows while their edges change the sample count, so students compare its share of each frame. > [Remember] The recorder sweeps through the selected spans again, tying duration to count and rate.
Data: synthetic: selected windows from shared glitch simulation
Why here: A shared clock isolates the change to sample count and connects the two durations to the same event.
Talk: Only one sample was changed in both spans. | The shorter span contains fewer baseline samples. | Write the window length next to each reported value.

## 78. `length-with-glitch` topic 3, signal, 1.75 min (ends at 113.55)
**Window length can change kurtosis much more than RMS.**
Text: 10,000 samples: RMS 1.83, K 6.3, crest factor 13.7. / 1,000 samples: RMS 1.98, K 27.2, crest factor 12.6.
Labels: RMS in m/s² / Time in s / Same glitch
Remember: A short window can exaggerate the influence of a rare event. Compare settings before comparing values.
Screen: Matched 0–1 s and −8 to 25 m/s² plots with a central mask in the lower panel and complete-window readout. Moves: both traces scroll steadily left while the lower bracket closes around the same glitch.
Steps: [Text 1] The long trace feeds through and its full window sends the calculated features to the long-span readout. > [Text 2] The lower bracket edges slide inward as the trace replays, so students compare the shorter result with the same spike height. > [Remember] Both traces keep advancing through their selected windows, making the greater change in kurtosis visible at the full-frame comparison.
Slider: Window buttons: 10,000 or 1,000 samples; start at 10,000
Data: synthetic: shared seeded glitch and its central subwindow
Why here: The matched scale shows why a change in feature values need not signal a change in machine behaviour.
Talk: Both selections include the same 25 m/s² point. | Because RMS changes here, crest factor moves down as kurtosis moves up. | Choose one setting for a trend where feasible.

## 79. `shape-limits` topic 3, limits, 1.05 min (ends at 114.6)
**Distribution shape leaves the timing question open.**
Text: To compare repeated events, retain the record and the window settings.
Labels: Shape summary / Original trace / Settings
Remember: Distribution summaries cannot locate an event in time. Keep the original signal for that question.
Screen: Running trace above its retained replay, with a window bracket and shape summary beside it. Moves: the original scrolls steadily left while a replay cursor sweeps right through the saved interval.
Steps: [Text 1] Peaks pass through the moving bracket and the replay cursor retraces their spacing, so students can recover timing from the saved samples. > [Remember] The bracket advances while another replay crosses the saved interval, showing which information travels with the summary.
Data: illustration
Why here: Timing sets up the next topic and keeps the meaning of a feature tied to how it was measured.
Talk: The preceding distribution measures use values without their order. | For D, replacing +2 by +20 gives kurtosis 5.68 and crest factor 2.77. The values describe the spike’s influence, not its cause. | Next we count crossings and changes directly.

## 80. `speed-outline` topic 4, outline, 1 min (ends at 115.6)
**Fast changes**
Text: Count threshold crossings, inspect neighbours and compare the speed of changes.
Screen: Active bell card on blue outline. Earlier cards full opacity, future cards at 40% including their words and drawings.
Steps: Ring the bell icon once and extend a short ripple from its active card.
Data: illustration
Why here: The outline ties three local computations to measurements of change.
Talk: Start with sign changes around a reference. | Then look at three successive readings. | Finish by comparing the variation of successive differences.

## 81. `why-crossings` topic 4, why, 1.15 min (ends at 116.75)
**Why learn zero crossings? A voice detector used them with direction.**
Text: A 2007 hands-free method combined adaptively thresholded zero-crossing information with spatial cues in noise. / Sign changes give a voice detector a cue it can combine with direction.
Labels: Crossing cue / Spatial cue / Schematic
Screen: Hands-free microphone schematic with a directional input and an unscaled signal strip. Moves: sound fronts travel from the speaker toward the microphone while the trace cursor advances steadily right.
Steps: [Text 1] The fronts spread toward the microphone as the unscaled cursor traces the input, so students locate the two cues named in the study. > [Text 2] The next fronts pass the microphone as the cursor crosses the centre line, showing what counting sign changes can contribute alongside direction.
Data: E35; abstract only, combined method
Why here: This use puts a crossing measurement beside an independent cue without implying it separates speech by itself.
Talk: The second cue uses the direction of the talker. | The abstract describes a combined detector. | We show the simpler crossing rule first.

## 82. `swing-middle` topic 4, analogy, 1.15 min (ends at 117.9)
**A swing can pass its middle more often without going higher.**
Text: Count a pass each time the swing travels across the line.
Labels: Centre stripe / Matched reach
Remember: Crossing counts describe how often a signal changes side relative to a reference.
Screen: Two swings with the same reach over chalk stripes. Moves: both swing alternately left and right while a shorter suspension sets a visibly faster pace on the right.
Steps: [Text 1] Both seats sweep over their stripe as counters register each pass, so students compare frequency with reach. > [Remember] The faster seat completes another pass while the slower one is between turns, so students see how crossings accumulate.
Data: illustration
Why here: Swings represent signed excursions, the line is zero and a peg is a selected sign transition. Mechanical swings illustrate the distinction between reach and speed.
Talk: A sweep across the centre is one pass. | A whole cycle would pass twice. | Discrete samples can miss some passes where a continuous picture cannot.

## 83. `crossing-definition` topic 4, definition, 1.8 min (ends at 119.7)
**Zero-crossing rate counts changes of sign per chosen interval.**
Text: Skip exact zeros here. Count opposite nonzero signs. / D: 7 crossings in 7 ms at 1 kHz, or 1,000 crossings/s.
Labels: Sample index / Acceleration m/s² / Crossing ticks
Remember: State the treatment of zeros and the time or sample denominator when reporting crossing rate.
Screen: D on ±2 m/s² with crossing ticks beneath the successive pairs. Moves: D feeds left one sample per beat and paired markers drop as consecutive nonzero signs are compared.
Steps: [Text 1] Alternating signs enter and each connecting segment cuts zero, so students see what qualifies for the tally. > [Text 2] After D fills, seven ticks travel into the numerator and elapsed time into the denominator, and the rate returns under the trace. > [Remember] Another full sweep retraces the crossings at the same clock rate, so students can read crossings per unit time.
Data: synthetic: shared D, assumed 1 kHz for rate example
Why here: The sliding pair fixes the counting rule, and the time interval fixes the denominator.
Talk: Some implementations make different choices for exact zeros. | Here positives and negatives alternate and no exact zeros occur. | Use the same reference and rate convention when comparing channels.

## 84. `offset-crossings` topic 4, before_after, 1.55 min (ends at 121.25)
**A positive offset can remove all counted zero crossings.**
Text: D has 7 crossings. D + 4 has 0. / Peak-to-peak stays 4 m/s².
Labels: Sample index / Acceleration m/s²
Remember: An offset can change zero crossings without changing peak-to-peak amplitude.
Screen: D and translated D on ±6 m/s², fixed zero reference and complete-window counts. Moves: both traces feed left one per beat while the translated replay rises as a whole.
Steps: [Text 1] D runs across zero repeatedly while the translated trace passes above it, so students compare the completed counts. > [Text 2] Both top and bottom guides travel upward with the lifted trace, so its vertical span stays equal to the original. > [Remember] The paired replay advances with the crossing counters active on complete frames, showing the role of the fixed baseline.
Data: synthetic: shared D and offset variant
Why here: Students see that the reference, rather than the changing waveform shape, removes the crossings.
Talk: The signed pattern relative to its own mean is unchanged. | The fixed reference is the issue here. | In practice small noisy crossings can also inflate the tally.

## 85. `why-tkeo` topic 4, why, 1.2 min (ends at 122.45)
**Why learn TKEO? It improved muscle-onset timing in a gait test.**
Text: Adding the operator reduced mean onset error from 124 ms to 55 ms across two methods. / The walking reference was set by eye. / A local change measure can help locate when a muscle burst begins.
Labels: Without 124 ms / With 55 ms / Visual reference / Schematic
Screen: Schematic person walking beside a fixed plot of reported mean errors. Moves: the walker strides left to right at an even pace as the illustrated leg muscles contract and relax.
Steps: [Text 1] Repeated strides carry the walker across the screen while the fixed study bars show the error comparison. > [Text 2] The leg continues flexing as the learner reads how the reference was set, so the animation stays an illustration of gait. > [Text 3] The next stride begins with another contraction, so students connect the operator to a rapid local change in muscle activity.
Data: E1; reported mean and visually determined experimental reference
Why here: The documented onset task gives students a reason to care about a local rather than whole-record measure.
Talk: The result compares methods on gait recordings. | The timing reference was determined by eye. | The number does not apply to every signal type. | The walker is schematic. The reported mean onset error refers to the experiment, whose reference was determined visually.

## 86. `struck-bell` topic 4, analogy, 1.1 min (ends at 123.55)
**A bell jumps into motion and gradually settles.**
Text: The first swings are both fast and large.
Labels: Strike / Fading swing
Remember: A local energy-like score can respond to fast and large changes over just a few samples.
Screen: A suspended bell with a clapper and three ghost positions at its edge. Moves: the clapper swings into the bell and the bell rocks with steadily shrinking swings after each illustrated strike.
Steps: [Text 1] The clapper strikes and the bell wall swings through its widest early excursions, so students see the abrupt start of vibration. > [Remember] The bell oscillates through successively smaller arcs, so students compare a strong local burst with its fading tail.
Data: illustration
Why here: Swing size and speed map to local amplitude and frequency. The strike marks a short event rather than a reading of mechanical energy.
Talk: A struck bell gives a compact burst rather than a lasting level shift. | The mark sequence stands for neighbouring observations. | The formula does not measure all physical energy in the bell.

## 87. `tkeo-definition` topic 4, definition, 1.9 min (ends at 125.45)
**TKEO compares one squared sample with its neighbours’ product.**
Text: TKEO[n] = x[n]² − x[n−1]·x[n+1]. / B at +4: 4² − 0 × 0 = 16 (m/s²)².
Labels: Left neighbour / Centre sample / Right neighbour
Remember: TKEO can be negative. It needs both neighbours and responds to amplitude and frequency.
Screen: B feeds a moving three-sample stencil with formula terms aligned under each position. Moves: B advances left one stem per beat while the stencil steps from one valid centre to the next.
Steps: [Text 1] A three-stem group moves under the stencil and copies of the centre and flanks flow into square and product, so students match each term to a position. > [Text 2] The 0, 4, 0 group advances inside and its result drops below the centre sample as the recorder continues. > [Remember] The stencil advances to the next neighbour triple, so students see why the two record endpoints have no centred score.
Data: synthetic: shared B and three-sample operator
Why here: Index-to-slot motion clarifies why the window is local and why two endpoint scores are missing.
Talk: TKEO stands for Teager–Kaiser energy operator. | It reacts to both amplitude and frequency. | Noise may be magnified. Some valid scores are negative.

## 88. `tkeo-signal` topic 4, signal, 1.7 min (ends at 127.15)
**A local score separates two impacts from a smooth swing.**
Text: A: 4 at each inner sample. / B: 0, 16, 0, 0, 0, 16.
Labels: Sample index / Acceleration m/s² / Score (m/s²)²
Remember: TKEO preserves where a local event occurred; a high score alone cannot identify it.
Screen: A and B on ±4 m/s² above aligned score strips on 0–16 and moving three-stem stencils. Moves: one marked shaft turn draws one A cycle as both sample streams feed left one position per beat.
Steps: [Text 1] The shaft turns and A enters consecutive triples, so students see the inner scores land at the same height. > [Text 2] B’s stem triples move through the second stencil and tall scores follow the two scored peak centres, so students see the localized response. > [Remember] Both stencils keep advancing on replay with endpoints blank, so students connect the score to its three-sample neighbourhood.
Data: synthetic: shared A and B; A uses exact ±2√2 behind rounded displays
Why here: Equal global RMS does not prevent their local score traces from differing strongly.
Talk: The smooth wave generates a steady local score. | B’s tall marks sit at the impact centres. | Noise can also create local peaks, so the score does not confirm a source.

## 89. `why-hjorth` topic 4, why, 1.1 min (ends at 128.25)
**Why learn Hjorth parameters? A seizure study used three per channel.**
Text: Researchers included activity, mobility and complexity in 13 EEG features per channel across 19 channels. / Hjorth features describe spread and speed of change in each trace.
Labels: 19 EEG channels / 13 inputs each / Schematic
Screen: Schematic EEG cap beside unscaled recording leads and the fixed study method. Moves: trace cursors sweep steadily right across the unscaled channels in synchrony.
Steps: [Text 1] The cursors run together across representative channels, so students see that the three named features belong to each channel’s larger set. > [Text 2] The traces keep drawing as the aligned cursors advance, so students connect Hjorth parameters to a time-domain channel description.
Data: E39; methods, contribution not isolated
Why here: Multiple descriptors were used because strength, speed and departure from a simple rhythm are different questions.
Talk: EEG records electrical signals from the scalp. | The study used 19 channels. | The method does not isolate how much these three contributed to detection.

## 90. `hjorth-activity-definition` topic 4, definition, 1.35 min (ends at 129.6)
**Hjorth activity measures the variance of the signal.**
Text: Activity = variance of samples. / D: variance 2.5 (m/s²)².
Labels: Mean line / Activity tile
Remember: Hjorth activity is the population variance of the original samples.
Screen: D over ±2 m/s² with a moving eight-sample frame and variance area. Moves: the sample strip feeds left one per beat and the squared distances flow down after the window fills.
Steps: [Text 1] Each stem approaches the mean guide and projects its distance into a square after selection, so students see what activity measures. > [Text 2] The areas combine and the mean squared area returns to the full D window, giving the reported activity in squared units. > [Remember] D advances again and the area reforms at the full window, so students see activity changes with spread.
Data: synthetic: shared D, population variance
Why here: Activity reuses the spread calculation as the first member of the family.
Talk: We already computed this quantity for D. | A constant offset leaves it unchanged. | It says how much readings vary, not how fast.

## 91. `hjorth-mobility-definition` topic 4, definition, 1.6 min (ends at 131.2)
**Hjorth mobility compares the spread of steps with signal spread.**
Text: Mobility = √(variance of successive differences ÷ signal variance). / If the variances are 1 and 4, mobility is 0.5 per sample.
Labels: Successive differences / Original samples
Remember: Mobility describes typical speed of change relative to amplitude variation.
Screen: Two demonstrations of variance areas labelled 1 and 4 in squared acceleration units, with a symbolic original and difference stream. Moves: matched cursors sweep right evenly while consecutive samples project down into successive differences.
Steps: [Text 1] The upper cursor advances across successive samples and their height difference drops into the lower lane, so students distinguish the two variances. > [Text 2] The illustrated areas travel into the ratio as the cursor keeps sweeping and the root value returns beside the difference lane. > [Remember] The cursor continues generating differences, so students see mobility is relative and expressed per sample.
Data: synthetic: illustrative variance inputs
Why here: The two trays signal which record goes in each part of the ratio.
Talk: The original signal supplies the denominator. | The difference between neighbours supplies the numerator. | This version is per sample. Multiply by sampling frequency to express a rate.

## 92. `hjorth-complexity-definition` topic 4, definition, 1.55 min (ends at 132.75)
**Hjorth complexity compares the mobility of steps with signal mobility.**
Text: Complexity = mobility of successive differences ÷ mobility of signal. / Example: 0.06 ÷ 0.03 = 2.
Labels: Step mobility / Signal mobility
Remember: Hjorth complexity compares two speeds of change and is unitless.
Screen: Original and successive-difference strips beside a common mobility ruler from 0 to 0.06 per sample. Moves: synchronized cursors sweep right at an even pace while the illustrative mobility brackets extend along the ruler.
Steps: [Text 1] Successive differences descend from the sweeping original cursor and feed the second mobility bracket, so students see the two levels of comparison. > [Text 2] The two bracket lengths slide into the fraction and return as a unitless ratio while the cursors continue across the strips. > [Remember] Another group of differences follows the moving cursor, so students can distinguish step mobility from signal mobility.
Data: synthetic: two teaching mobility values
Why here: The extra difference step explains why this ratio describes more than variation of the raw record.
Talk: The mobility of the differences uses their own successive differences. | A pure sine is near one in our sampled examples. | A flat record can cause a zero denominator.

## 93. `hjorth-signal` topic 4, signal, 2.05 min (ends at 134.8)
**Faster and mixed swings change different Hjorth parameters.**
Text: 50 Hz / 100 Hz / mixed: mobility 0.031 / 0.063 / 0.089 per sample. / Complexity 1.00 / 1.00 / 2.02.
Labels: Time ms / Amplitude m/s² / 50 Hz / 100 Hz / 50 + 300 Hz
Remember: A faster single sine raises mobility while complexity can remain near one.
Screen: Three 0–40 ms views at ±1.5 m/s² with readouts from 1 s frames at 10 kHz. Marked phasors for 50, 100 and the mixed 50 plus 300 Hz. Moves: all phasors turn clockwise, slowed together for viewing, and their projections feed new points into the scope in exact phase.
Steps: [Text 1] The faster shaft turns twice per slow shaft cycle and the mixed view adds the faster phasor at the drawing cursor, so students compare mobility after the full windows fill. > [Text 2] The traces keep drawing phase by phase while the complete-window complexity values follow, so students see the two sines agree but the mixture changes. > [Remember] The phasors advance through more cycles and the difference strips replay in sync, separating faster simple motion from added variation.
Data: synthetic: shared 10 kHz sine and mixture examples
Why here: Two simple oscillations separate mobility from complexity before the mixed wave raises both.
Talk: Known frequencies were set when synthesising the waves. There is no spectrum on this slide. | Both pure sines have activity 0.5; the mix has 0.625 in squared units. | Differencing can magnify noise and a high result is not a diagnosis.

## 94. `speed-limit` topic 4, limits, 1.05 min (ends at 135.85)
**Different sample clocks can change comparisons of fast motion.**
Text: Use the same clock and review the raw trace before comparing speed summaries.
Labels: Sample clock / Original trace
Remember: Per-sample speed measures need a stated sampling rate and consistent handling of noise.
Screen: One continuous curve and two sampling cursors with different tick spacing. Moves: both cursors travel right at the same display speed while sample flashes use different cadences.
Steps: [Text 1] The cursors traverse the same slope and leave samples at different gaps, so students see why sample-to-sample changes can differ. > [Remember] Continued sweeps at matched sampling rates align the dots, so students see what clock consistency gives the comparison.
Data: illustration
Why here: Sample clock visibility keeps students from comparing per-sample measures as though they were rates on the same clock.
Talk: Successive differences are between selected sample times. | The spacing changes what a typical step looks like. | We carry that same idea into muscle-signal counts.

## 95. `muscle-outline` topic 5, outline, 1 min (ends at 136.85)
**Muscle activity**
Text: Compare total movement, turns and large steps. State the threshold for counts.
Screen: Blue outline on pencil card, earlier cards full and later cards at 40% with captions.
Steps: Trace a short jagged pencil route inside the active card.
Data: illustration
Why here: All three measures reuse neighbouring differences, so one trace can teach their distinct uses.
Talk: Electrodes measure muscle activity as voltage over time. | We use a short trace with simple steps. | Count sizes and directions separately.

## 96. `why-waveform-length` topic 5, why, 1.1 min (ends at 137.95)
**Why learn waveform length? It followed breathing effort in a study.**
Text: In ten sleepers, this muscle-signal summary tracked breathing effort with R above 0.6. / It was among the measures least affected by noise. / Waveform length tracks how much the muscle signal changes in a window.
Labels: 10 sleepers / R above 0.6 / Schematic
Screen: Schematic sleeping figure and electrode with an unscaled recorder and fixed study association. Moves: the chest rises and falls in a gentle even rhythm while the cursor advances right.
Steps: [Text 1] The chest rises and falls during a sweep of the unscaled recorder, so students see what effort the study compared. > [Text 2] Another breath expands the chest while the cursor continues, leaving the noise finding as a fixed report result. > [Text 3] The recorder keeps advancing as breathing continues, so students connect the summary to accumulated movement in the trace.
Data: E41; ten sleepers, abstract and limitations
Why here: The breathing signal gives a use for changes between neighbours.
Talk: The comparison concerns recordings in ten sleepers. | The reported link is a study association. | Our common numbers are teaching examples in acceleration units.

## 97. `pencil-route` topic 5, analogy, 1.25 min (ends at 139.2)
**A pencil can record distance, turns and large moves.**
Text: Mark what each move adds and where the direction reverses.
Labels: Route / Turns / Long move
Remember: Neighbouring differences contain size and direction, which support different summaries.
Screen: Pencil follows five stair platforms with markers beside vertical segments and direction changes. Moves: the pencil travels left to right at a steady pace, climbing or dropping at each step.
Steps: [Text 1] The pencil climbs, drops and climbs again, so students compare distances with reversals of direction. > [Remember] It traces the route again as the longest vertical move takes more travel, so students see why the measures answer different questions.
Data: illustration
Why here: Vertical moves map to sample differences, rings to reversals and the long outline to a large step.
Talk: Only vertical changes count here. | A diagonal path has a Euclidean length, which we are not using. | Keep the same route for the other counts.

## 98. `waveform-length-definition` topic 5, definition, 1.7 min (ends at 140.9)
**Waveform length adds the magnitudes of adjacent differences.**
Text: WL = sum of absolute successive differences. / For S: 2 + 1 + 3 + 1 = 7 m/s².
Labels: Sample index / Acceleration m/s²
Remember: Waveform length measures total absolute vertical change.
Screen: S at indices 1–5, 0–5 m/s² with a moving frame and vertical difference arrows. Moves: five stems feed left one per beat and absolute differences unfold into a single horizontal total.
Steps: [Text 1] The stems enter and successive arrows connect each pair, with negative arrows turning upward to show their magnitude. > [Text 2] The completed frame sends the four lengths into the total and the result returns beside S. > [Remember] As S replays, the arrows join end to end again so students see why up and down both increase length.
Data: synthetic: shared teaching S; not measured EMG
Why here: The moving arrows show why upward and downward changes both add.
Talk: This teaching trace uses acceleration units. | Electrode data use voltage units. | Longer windows can add more terms.

## 99. `waveform-length-signal` topic 5, before_after, 1.3 min (ends at 142.2)
**A constant shift leaves the path length unchanged.**
Text: S and S + 4 both have waveform length 7 m/s². / The four vertical differences stay the same.
Labels: Sample index / Acceleration m/s²
Remember: A constant offset cancels from all adjacent differences.
Screen: Aligned S and S + 4 on 0–9 m/s², with a five-sample frame on each replay. Moves: both streams feed left one stem per beat while the amber copy rises by four units.
Steps: [Text 1] Both traces fill and feed their absolute differences into the separate live totals, so students see their completed lengths match. > [Text 2] The amber trace lifts with its arrows still attached, so students see each arrow retain its length. > [Remember] The five stems travel through both frames again and the totals settle together, showing what the offset leaves unchanged.
Data: synthetic: shared S plus a constant teaching offset
Why here: The shift leaves adjacent changes intact and explains the offset independence.
Talk: Both endpoints travel upward together. | Subtraction cancels a constant offset. | Noise can still add path length.

## 100. `why-turns` topic 5, why, 1.15 min (ends at 143.35)
**Why learn slope sign changes? A study used them for typing.**
Text: Three people typed Korean text using leg muscles. / Three measures including slope sign changes recognised five commands with 90% mean accuracy. / Slope sign changes describe local reversals in a muscle signal.
Labels: 3 participants / 5 commands / Mean 90% / Schematic
Screen: Schematic leg with electrode overlay and a fixed statement of the combined study result. Moves: the lower leg flexes and extends at an even illustrative pace while an unscaled cursor sweeps right.
Steps: [Text 1] The leg flexes as the cursor traces an unscaled channel, so students locate the muscle measurement. > [Text 2] The leg extends and the cursor keeps running while students read the combined recognition finding. > [Text 3] The leg flexes again as the cursor advances, so students connect the shape of the signal to a feature that counts reversals.
Data: E42; combined result from three healthy participants
Why here: A count of direction changes supplies one input to a control task.
Talk: The participants were healthy. | The result combines three measures. | The report gives no isolated accuracy for the count here.

## 101. `slope-change-definition` topic 5, definition, 1.65 min (ends at 145)
**Slope sign changes count reversals in successive differences.**
Text: SSC counts adjacent steps with opposite nonzero signs. / S: +2, −1, +3, −1 gives 3 reversals before any threshold.
Labels: Step direction / Turn count
Remember: Slope sign changes count turns even when the whole signal lies above zero.
Screen: S at 0–5 m/s² with a sliding stencil over adjacent differences. Moves: S feeds left one stem per beat and paired difference arrows flip direction at each reversal.
Steps: [Text 1] The stencil advances across two adjacent steps and sends opposed arrows down to the count, so students see what qualifies. > [Text 2] The full S window sends all four step directions past the stencil and the three reversals accumulate beside it. > [Remember] A fresh replay repeats the changes in direction, so students distinguish turns from crossings of zero.
Data: synthetic: shared S without threshold
Why here: The separate step strip focuses on direction instead of on crossing the zero line.
Talk: All S readings are positive. | This count still finds three turns. | Zero differences do not count as a sign in this rule.

## 102. `deadband-definition` topic 5, definition, 1.45 min (ends at 146.45)
**A deadband ignores steps below a chosen magnitude.**
Text: With threshold 2 m/s², both steps at a turn must reach 2. / S has 0 qualifying turns at that setting.
Labels: Step magnitude / Threshold 2
Remember: For this SSC rule, count a reversal only when both steps meet the threshold.
Screen: S and its magnitude bars 2, 1, 3, 1 below a horizontal threshold at two. Moves: the trace feeds left at one stem per beat while adjacent bar pairs slide under the threshold ruler.
Steps: [Text 1] Adjacent magnitude bars travel under the ruler and each pair tests both tips, so students locate an undersized neighbour. > [Text 2] The last candidate pair passes the ruler and no turn makes it into the completed tally, so students can check why. > [Remember] The four bars feed across the ruler again, showing how one short step suppresses a turn.
Data: synthetic: shared S and a teaching threshold
Why here: Checking both neighbours distinguishes this rule from counting large individual steps.
Talk: The threshold has the unit of the difference. | Equality qualifies in this convention. | A threshold can quiet small flips due to noise.

## 103. `turns-signal` topic 5, signal, 1.4 min (ends at 147.85)
**Small reversals can disappear as the threshold rises.**
Text: S gives 3, 0 and 0 reversals at thresholds 1, 2 and 3 m/s².
Labels: Sample index / Acceleration m/s² / Accepted turn
Remember: Higher thresholds can suppress noise counts and reject meaningful reversals.
Screen: S with live threshold and marked candidates at samples 2–4. Moves: the trace feeds left one stem per beat while the threshold ruler rises in discrete steps.
Steps: [Text 1] S fills at the starting rail and its three turns feed the tally; lifting the rail and replaying suppresses them as undersized neighbours pass. > [Remember] The same arrows keep reversing under the selected rail, so students see that the threshold changes which turns count.
Slider: Threshold 1–3 m/s² in steps of 1; start at 1
Data: synthetic: shared S and assigned thresholds
Why here: The waveform keeps its turns while the chosen convention changes which ones count.
Talk: Threshold one accepts equality. | Two removes all three in this record. | A large threshold can discard valid activity.

## 104. `why-large-steps` topic 5, why, 1.1 min (ends at 148.95)
**Why learn Willison amplitude? It helped with fewer muscle channels.**
Text: A comparison reported better hand-movement recognition with few channels and a moving arm. / Counting larger changes gives the recogniser a feature from each available channel.
Labels: Moving arm / Few channels / Schematic
Screen: Moving schematic forearm beside a fixed study note about fewer channels. Moves: the arm sweeps side to side at a gentle pace while its fingers flex and the unscaled muscle cursor advances.
Steps: [Text 1] The arm keeps sweeping as the fingers flex and the trace cursor runs, so students see the movement condition in the comparison. > [Text 2] The forearm continues through its arc as students read why large changes are a usable summary with fewer channels.
Data: E12; abstract, applicable to fewer channels and dynamic movement
Why here: The thresholded count has a stated use case with the conditions visible.
Talk: This compared multiple datasets. | The abstract reports a benefit under the displayed conditions. | The benefit cannot be assumed for other settings.

## 105. `willison-definition` topic 5, definition, 1.65 min (ends at 150.6)
**Willison amplitude counts steps at or above a threshold.**
Text: WAMP = count of absolute differences ≥ threshold. / S at 3 m/s²: only the step from 2 to 5 qualifies. WAMP = 1.
Labels: Threshold 3 / Qualifying step
Remember: WAMP counts sufficiently large individual changes regardless of direction.
Screen: S above four difference bars and a threshold at 3 m/s². Moves: the five readings feed left one stem per beat and each difference extends upward toward the rail.
Steps: [Text 1] Each successive difference rises beneath the threshold, so students see which bars touch or exceed it. > [Text 2] The 2-to-5 difference reaches the rail and sends one count back to the full window as the last step arrives. > [Remember] Another sweep brings the same large step to the rail, so students see why equality qualifies.
Data: synthetic: shared S and threshold three
Why here: An exact tie makes the equality convention visible on an individual step.
Talk: A downward change of three also qualifies. | The threshold has a unit, but WAMP is a count. | A step needs no reversal to qualify.

## 106. `willison-signal` topic 5, signal, 1.5 min (ends at 152.1)
**One step count can change while the path stays fixed.**
Text: On S, threshold 2 counts 2 steps. Threshold 3 counts 1. / Waveform length stays 7 m/s².
Labels: Sample index / Acceleration m/s² / Counted step
Remember: A threshold change can alter WAMP even with an identical signal.
Screen: S and four linked bars beside a stepped rail and a live path-length ruler. Moves: the recorder feeds left one stem per beat while the rail rises or falls between its two settings.
Steps: [Text 1] Two bar tips cross the lower rail on replay and one meets the higher rail, so students compare the completed counts. > [Text 2] The same four differences keep feeding into the path sum, so students see why its value holds. > [Remember] The input runs another loop under the selected rail, displaying the count and length together after the frame fills.
Slider: Threshold buttons: 2 or 3 m/s²; start at 2
Data: synthetic: shared S
Why here: The independent tile separates tuning a count from changing the signal.
Talk: All difference magnitudes stay the same. | Only the accepted set changes. | Keep a common threshold when comparing counts.

## 107. `muscle-limits` topic 5, limits, 1.15 min (ends at 153.25)
**A large count can come from movement or measurement noise.**
Text: Retain channel, duration and threshold with the count.
Labels: Trace / Channel / Duration / Threshold
Remember: Report sensor channel, window duration and threshold with movement counts.
Screen: A schematic forearm and trace window beside the recorded settings. Moves: the forearm flexes steadily while the trace cursor sweeps right and successive steps feed a tally.
Steps: [Text 1] The arm flexes as the cursor follows the selected trace and its frame setting, so students locate the source of the count. > [Remember] The trace replays at the saved threshold as the arm continues moving, so students see the context required to compare counts.
Data: illustration
Why here: The metadata make counting results interpretable across recordings.
Talk: Two electrodes can see different amplitudes. | State the threshold in the signal unit. | Next we describe variety in the recorded patterns.

## 108. `order-outline` topic 6, outline, 1 min (ends at 154.25)
**Order and repetition**
Text: Count values or short patterns. Shift a copy when the question is repetition.
Screen: Blue frame highlights stencil card, prior cards full and future cards at 40% including drawings.
Steps: Move the stencil one spacing against a row of printed marks.
Data: illustration
Why here: The outline separates variety of values, variety of order and the spacing of repetitions.
Talk: Start with counts in bins. | Then count patterns of adjacent samples. | Finish by comparing samples with a shifted copy.

## 109. `why-shannon` topic 6, why, 1.2 min (ends at 155.45)
**Why learn Shannon entropy? A battery study used it in a warning system.**
Text: A vehicle study reported about 10 minutes of advance warning in its verification. / The method used reconstructed voltages and sliding-window entropy. / Shannon entropy tracks how the spread across voltage bins changes from window to window.
Labels: Reconstructed voltage / About 10 min / Schematic
Screen: Cell schematic with an unnumbered retrospective time strip and fixed report annotation. Moves: an unscaled cursor sweeps right at constant display speed beside the cell.
Steps: [Text 1] The cursor traverses the unscaled strip while students read the study’s reported advance. > [Text 2] The cursor carries an unnumbered trailing bracket along that strip, so students locate the sliding-window step in the reported method. > [Text 3] It sweeps across another span as the bracket continues following, so students connect the feature to changing uncertainty.
Data: E17; abstract only, count and warning reference unspecified
Why here: The pipeline motivates measuring how unpredictable a group of readings is without assigning all warning performance to the feature.
Talk: The abstract does not state how many vehicles were in the verification. | The result belongs to the whole pipeline. | Keep this distinct from the retrospective accident in the opening. | The abstract leaves the number of vehicles and warning reference unspecified. The cursor only illustrates reading a stream.

## 110. `cups-and-balls` topic 6, analogy, 1.1 min (ends at 156.55)
**Four equally filled cups make the next label harder to guess.**
Text: Concentrating all the balls in one cup makes the label certain.
Labels: Four cups / Eight balls
Remember: Shannon entropy is higher when bin probabilities are spread more evenly.
Screen: Four transparent cups and eight equal balls that can roll between chutes. Moves: the balls roll in one per beat, then travel down converging chutes into one cup.
Steps: The balls roll into four cups two apiece, so students compare equal chances when drawing a ball blind. > [Text 1] The balls roll down the chutes into one cup, so students see every possible draw now has the same label. > [Remember] The balls redistribute on replay, so students compare the uncertainty of equal and concentrated counts.
Data: illustration
Why here: The cups are amplitude bins and the ball proportions are probabilities. A hidden draw stands for an independent value picked from the record.
Talk: Equal groups give no preferred label. | One full cup makes the label certain. | The game ignores the original order of drawing, just as this histogram-based calculation does.

## 111. `shannon-definition` topic 6, definition, 1.95 min (ends at 158.5)
**Shannon entropy measures how uncertain the next value bin is.**
Text: H = −Σ p log₂(p), where p is a bin’s sample proportion. / Four equally filled bins: H = 2 bit. One filled bin: H = 0 bit.
Labels: Bin / Sample count / Bits
Remember: State the binning scheme when interpreting Shannon entropy from a sampled signal.
Screen: Four value-bin cups with count scale 0–8 and a probability lane under the formula. Moves: value tokens roll into the cups at one per beat and the proportions flow into the sum from a complete group.
Steps: [Text 1] Tokens enter the cups and their count fractions travel under the logarithms, so students match each probability with its bin. > [Text 2] Equal counts feed the first calculation, then the next replay rolls every token into one cup and the output returns to that bin view. > [Remember] The tokens follow the two routing patterns again, so students compare the uncertainty of their completed counts.
Data: synthetic: two assigned teaching distributions
Why here: Matching cups to terms links the equation to the uncertainty comparison students just saw.
Talk: Each term is the probability times the surprise of its bin. | A bin with zero probability contributes zero by convention. | Here signal entropy is about unpredictability of values, separate from entropy in thermodynamics.

## 112. `shannon-signal` topic 6, before_after, 1.6 min (ends at 160.1)
**Uneven bin counts give less uncertainty than equal counts.**
Text: Four equally filled bins give 2 bit. / Moving four tokens into one bin gives counts 6, 1, 1, 0 and H = 1.06 bit.
Labels: Amplitude bin / Sample count / Entropy bit
Remember: Histogram-based entropy can change when bin edges change, even with the same samples.
Screen: Before and after eight-sample strips on −5 to 5 m/s² with matched bins split at −2, 2 and 4.5. Moves: stems feed left one per beat while their copies fall into bins and the completed-window entropy updates.
Steps: [Text 1] The first replay sends two samples into each bin until the full frame produces equal proportions. > [Text 2] Four sample heights move to zero on the edited replay, their copies drop into the bin around zero, and the entropy falls once the frame fills. > [Remember] Both records keep feeding their trailing brackets, so students compare changing counts with the computed uncertainty.
Data: synthetic: assigned before and after distributions. The final counts equal those of shared B with one empty bin.
Why here: Comparing matched bins before and after four amplitude changes isolates how concentration lowers measured uncertainty.
Talk: The bins and the sample count stay fixed. | The final proportions are 0.75, 0.125, 0.125 and zero. | Changing the bin edges could change the value. Reordering the samples would leave these counts alone. | This is uncertainty of sample bins. Thermodynamic entropy concerns a different quantity.

## 113. `why-pattern-entropy` topic 6, why, 1.15 min (ends at 161.25)
**Why learn permutation entropy? An arc detector used pattern information.**
Text: A laboratory solar-arc study reported 98.10% measured-data accuracy for its full detection pipeline. / Permutation entropy supplies information about the order of nearby readings.
Labels: Pattern measure / Other processing / 98.10% overall / Schematic
Screen: Schematic PV array beside the fixed whole-pipeline finding and an unnumbered signal strip. Moves: light rays travel steadily toward the panel and an unscaled cursor sweeps right across the strip.
Steps: [Text 1] Light rays reach the array as the cursor traverses the strip, so students identify the setting of the laboratory pipeline. > [Text 2] The cursor continues into the next unscaled segment so students see where a local pattern feature belongs in a longer chain.
Data: E11; laboratory and whole-chain accuracy
Why here: The source motivates using an order measure while assigning performance to the full tested chain.
Talk: Arc detection concerns a dangerous electrical fault in a system. | The report used a multiscale version of the measure. | Our definition stays with a simple three-sample pattern.

## 114. `drum-orders` topic 6, analogy, 1.15 min (ends at 162.4)
**The same drum strengths can play in different orders.**
Text: One machine always plays soft, medium, loud. Another varies the order.
Labels: Soft / Medium / Loud
Remember: Permutation entropy tracks variety in short rank orders of neighbouring samples.
Screen: Two silent drum machines with soft, medium and loud strokes shown by matched vertical travel. Moves: the sticks fall once per beat and rebound, cycling through fixed and varied orderings.
Steps: [Text 1] The two sets of sticks fall and rebound through their sequences, so students compare equal stroke sizes presented in different orders. > [Remember] Both machines deliver another three-beat group, showing why a repeated pattern is easier to anticipate.
Data: illustration
Why here: Bar heights stand for sample ranks within a short group. Play order maps to an ordinal pattern; no audio is required.
Talk: Words soft and loud name relative heights here. | A machine uses separate beats. Our groups can overlap. | The measure counts kinds of order rather than exact magnitudes.

## 115. `permutation-definition` topic 6, definition, 1.9 min (ends at 164.3)
**Permutation entropy measures uncertainty in short rank patterns.**
Text: Order 3: rank each triple. H = −Σ p log₂(p), with p the fraction for each pattern. / 1, 2, 3, 4, 5, 6 gives one pattern and 0 bit.
Labels: Three-sample group / Rank 1 < 2 < 3
Remember: With only one observed ordering, permutation entropy is zero even if amplitudes keep changing.
Screen: Increasing sequence at indices 1–6 and six pattern slots beneath a three-sample bracket. Moves: samples feed left at one per beat while the bracket slides one position for each new group.
Steps: [Text 1] The bracket advances and each triple sends its ranks into the same pattern slot, so students see what order three counts. > [Text 2] Once the full record has passed, the occupied fraction flows into the formula and the zero result returns beside the recorder. > [Remember] Each subsequent triple feeds the same on replay, so students see certainty in pattern even as heights increase.
Data: synthetic: shared increasing series
Why here: Repeated ranks despite changing values make clear what the measure discards.
Talk: Order three refers to the size of each group. | Six different orders are possible without ties. | Choose how to handle ties. Here all examples have distinct values within each group.

## 116. `permutation-signal` topic 6, signal, 1.75 min (ends at 166.05)
**Three observed rank patterns make the order less predictable.**
Text: 4, 7, 9, 10, 6, 11, 3 gives counts 2, 2, 1 of 5. / H = 1.52 bit. Order-3 maximum = log₂(6) = 2.58 bit.
Labels: Sample index / Value / Pattern counts
Remember: Permutation entropy depends on pattern length, spacing and how ties are handled.
Screen: Seven stems on indices 1–7 and values 0–12, three-position stencil and six pattern slots. Moves: stems feed left one per beat and the stencil advances at each valid triple.
Steps: [Text 1] Five triples travel through the stencil and send their ranking to slots, so students count the three observed patterns. > [Text 2] The completed counts divide by the total and flow into the entropy formula while a parallel uniform comparison uses all six slots. > [Remember] The heights replay and their rank-pattern counts accumulate again, showing why observed entropy falls below the maximum.
Data: synthetic: shared seven-value series, rank strings refer to rank in sample order
Why here: Counting the actual triples explains the difference from the single observed pattern.
Talk: The third and fifth triples both have ranks 231. | The fourth triple has ranks 213. | The maximum is for equal probabilities of all six orders, not necessarily achievable in a five-pattern window.

## 117. `why-repetition` topic 6, why, 1.2 min (ends at 167.25)
**Why learn autocorrelation? A waist sensor described walking regularity.**
Text: A 2011 study compared five people with Parkinson’s disease and five healthy young adults. / It used waist acceleration to describe step and stride regularity. / Autocorrelation compares a trace with itself to assess how regularly the movement repeats.
Labels: Waist sensor / Step and stride / Schematic
Screen: Schematic walker with a waist sensor and an unscaled strip. Moves: the walker strides left to right at a steady illustrative pace while the cursor sweeps right.
Steps: [Text 1] The walker crosses the screen as the cursor advances, so students locate the walking study’s measurement setting. > [Text 2] Successive strides advance the unscaled strip, so students connect the waist measurement to repeated movement. > [Text 3] The walker keeps stepping as the cursor sweeps another span, illustrating why the spacing of repeats can describe regularity.
Data: E40; method and sample, groups differ in age
Why here: The rate and regularity task needs information about spacing that an amplitude summary cannot retain.
Talk: The study reported group differences in its data. | The groups also differ in age. | This is an illustration of the feature’s job, not a diagnostic rule.

## 118. `stencil-repeat` topic 6, analogy, 1.1 min (ends at 168.35)
**A shifted stencil lines up once per repeat.**
Text: At one spacing the matching marks line up again.
Labels: Fixed strip / Moving stencil
Remember: A repeat interval can appear as alignment when a shifted copy meets the original.
Screen: Fixed alternating star and circle strip with a transparent copy. Moves: the transparent strip slides right at a steady speed one motif spacing per beat.
Steps: [Text 1] The stencil slides through one mismatch and into alignment, so students see which spacing makes the marks coincide. > [Remember] It continues across the base and realigns at the next repeat, so students tie the match to a regular distance.
Data: illustration
Why here: The shift is a sample delay and matching marks represent similar values at that delay. Shorter strips have fewer overlapping pairs.
Talk: One slot breaks the match and two restore it. | The ends no longer overlap after shifting. | Real signals have weights and may not repeat perfectly.

## 119. `lag-definition` topic 6, definition, 1.35 min (ends at 169.7)
**Lag is the amount by which a copy is shifted.**
Text: A lag of 2 samples at 1 kHz equals 2 ms.
Labels: Fixed copy / Lag 2 samples
Remember: Lag in samples becomes seconds after multiplication by the sampling period.
Screen: Blue original over an amber copy on indices 1–6 and 1 ms per position. Moves: the copy travels right one slot per beat while the blue reference stays anchored.
Steps: [Text 1] The amber copy slides at the labelled sample cadence and sends its two-slot displacement to the time conversion, so students see where two milliseconds comes from. > [Remember] The copy glides back and repeats the shift, so students can measure lag as a distance along the time axis.
Data: synthetic: six positions and assigned teaching sample period
Why here: A specific unit conversion separates shift measured in samples from elapsed time.
Talk: The number of slots is an index difference. | Multiply by sample period for time. | Part 10 goes deeper into shift conventions and correlation.

## 120. `autocorrelation-definition` topic 6, definition, 1.9 min (ends at 171.6)
**Autocorrelation compares a signal with a shifted copy of itself.**
Text: Here average pair products of overlapping, zero-mean samples. / For +1, −1, +1, −1: lag 1 gives −1. Lag 2 gives +1.
Labels: Fixed trace / Shifted copy / Pair average
Remember: Autocorrelation measures similarity to a delayed copy, using a stated centring and scaling convention.
Screen: Two four-position ±1 strips with a moving cursor and pair product lane. Moves: the original feeds left at one per beat and the copied frame slides right through integer lags.
Steps: The shifted copy glides against the original so students see which readings share a column. > [Text 1] Overlapping pairs send products into the average while unpaired stems pass without a product, so students see the overlap rule. > [Text 2] The copy shifts from lag one to lag two as the two sets of products travel into their calculations and return opposite signs. > [Remember] The comparator keeps sweeping the overlap, showing how a shift can change agreement to opposition.
Data: synthetic: alternating unit teaching samples, overlap average convention
Why here: Alternating matching and opposing signs make the arithmetic and the recurrence visible together.
Talk: We chose a simple overlap average here. Other conventions normalise differently. | The score at a nonzero shift can flag repetition. | Part 10 treats correlation in more depth.

## 121. `autocorrelation-signal` topic 6, signal, 1.65 min (ends at 173.25)
**A repeating trace lines up at its repeat spacing.**
Text: For six alternating ±1 samples, lag 1 opposes and lag 2 matches. / At larger lags, fewer pairs overlap.
Labels: Sample index / Overlap / Pair products
Remember: A positive peak at a nonzero lag can suggest repetition. Check how many samples support it.
Screen: Six alternating stems on a ±1 scale with moving trailing frame, shifted copy and overlap lane. Moves: the source feeds left one per beat and the copy glides right in sample steps.
Steps: [Text 1] At lag one the aligned stems point opposite ways and at lag two they point alike, so students see the products reverse sign. > [Text 2] The copy moves farther right and paired columns leave the overlap, so students see why fewer comparisons remain. > [Remember] The complete record replays at the selected lag as the overlapping product average updates, tying the match to the spacing.
Slider: Lag slider 0–4 samples; start at 1
Data: synthetic: six assigned alternating samples
Why here: The sample pairing shows both the repeat and why very large lags use less support.
Talk: The repeat spacing is two samples in this signal. | Four samples gives one more repeat interval but fewer pairs. | A periodic-looking peak from a very short overlap deserves caution.

## 122. `order-limits` topic 6, limits, 1.1 min (ends at 174.35)
**The same record can answer three different questions about order.**
Text: Choose value uncertainty, pattern uncertainty or repeat spacing to match the decision.
Labels: Amplitude bins / Rank patterns / Repeat spacing
Remember: Choose the summary by whether the decision needs values, local order or repeat timing.
Screen: One streaming strip feeds a value bin lane, rank stencil and displaced copy. Moves: samples feed left one per beat while the stencil advances and the copy shifts right.
Steps: [Text 1] Samples fall into bins, successive triples pass through the moving stencil, and the offset copy slides across the original, so students compare the three questions. > [Remember] The same stream feeds each process again, so students see why the decision determines what to count or align.
Data: illustration
Why here: Students carry forward three specific questions instead of treating these measures as interchangeable.
Talk: Shannon entropy of amplitude bins ignores order. | Permutation entropy keeps local rank information. | Autocorrelation asks about alignment across shifts. | Next we combine measures to make a decision.

## 123. `decision-outline` topic 7, outline, 1 min (ends at 175.35)
**Decisions**
Text: Keep measurement settings with each number. Compare several summaries and inspect the waveform.
Screen: House blue panel with bearing card active. Earlier cards full opacity, final card at 40% including its caption.
Steps: Lift the bearing card and connect it to the small trace drawn beneath it.
Data: illustration
Why here: This topic puts each calculation into a decision chain with a trace review step.
Talk: First check what changed in acquisition or preparation. | Then compare indicators that answer different questions. | The motor case brings the whole sequence together.

## 124. `why-preprocessing` topic 7, why, 1.2 min (ends at 176.55)
**Why learn mean removal? Gravity changed activity estimates.**
Text: Wrist and hip sensors also measured gravity. / Three measures removing gravity explained 30–36% of variation in daily activity energy. The measure retaining it explained 26%. / Mean removal can remove a fixed offset.
Labels: Removed gravity / Kept gravity / Schematic
Screen: Schematic walker with fixed wrist and hip sensors and a report comparison on a 0–40% ruler. Moves: the walker moves steadily left to right and both sensors rotate with the corresponding limbs.
Steps: [Text 1] The wrist swings and the hip rocks as the wearer walks, so students see the attachments change orientation relative to gravity. > [Text 2] The walker continues while the fixed report values are compared, so students connect the comparison to sensor orientation. > [Text 3] Another stride rotates the wrist again, so students see why reference level needs attention before summarising motion.
Data: E57; study comparison; does not isolate simple mean subtraction
Why here: Gravity shows that preparation can change which part of a sensor reading a summary describes.
Talk: The wrist and hip are the mounting locations used in the study. | The explained variation values apply to the reported activity-energy comparison. | Simple mean subtraction is our classroom link. The study compared gravity-removal measures.

## 125. `raised-shelf` topic 7, analogy, 1.15 min (ends at 177.7)
**A shelf can lift everything without changing their relative heights.**
Text: A tilted shelf also changes height differently along the row.
Labels: Level lift / Tilted shelf
Remember: A constant offset and a changing baseline need different checks.
Screen: Four blocks ride a shelf above a fixed floor ruler. Moves: the shelf first rises vertically at a steady lift speed and then tilts slowly about its left end.
Steps: [Text 1] The shelf rises with all blocks then tilts, so students see equal shifts in the first motion and different shifts in the second. > [Remember] The shelf returns level and lowers with the blocks moving together, showing what subtraction of one height can reverse.
Data: illustration
Why here: Floor maps to zero, uniform lift to constant offset and tilt to a changing baseline. The ordered positions stand for times.
Talk: A bubble level tells us whether the shelf is tilted. | We may not have an independent reference for a changing sensor baseline. | A slow change can be real motion too.

## 126. `offset-definition` topic 7, definition, 1.6 min (ends at 179.3)
**Mean removal subtracts one constant from every sample.**
Text: Centred sample = sample − window mean. / For D + 4, subtract 4 m/s². The first value goes from 5 to 1 m/s².
Labels: Sample index / Acceleration m/s² / Mean +4
Remember: Mean removal preserves differences between samples and centres their values at zero.
Screen: D + 4 feeding an eight-sample frame above a centred output on −2 to 6 m/s². Moves: stems feed left one per beat and output copies descend by the completed window mean.
Steps: [Text 1] The shifted samples fill the bracket and send a mean to the subtraction, so students locate the constant being removed. > [Text 2] The first stem copy travels down by that constant as the others follow, so students trace the worked subtraction back to the picture. > [Remember] Another full frame feeds the same operation so students see every value move the same amount.
Data: synthetic: shared D and D + 4
Why here: The line and samples move together, preserving differences while altering measurements relative to zero.
Talk: The window’s mean is estimated from those samples. | Mean removal is useful when the mean represents a nuisance offset. | A real steady load or slowly changing baseline deserves separate treatment.

## 127. `baseline-before-after` topic 7, before_after, 1.9 min (ends at 181.2)
**Removing an offset changes RMS but leaves SD unchanged.**
Text: D + 4: mean 4, RMS 4.30 and SD 1.58 m/s². / Centred D: mean 0, RMS and SD both 1.58 m/s².
Labels: Before / Centred / Acceleration m/s²
Remember: Removing a constant changes mean and possibly RMS or crossings while leaving SD and peak-to-peak unchanged.
Screen: D + 4 and centred D on matched indices and −2 to 6 m/s² scales, with eight-value guides. Moves: stems feed left one per beat and centred copies travel down in lockstep.
Steps: [Text 1] The shifted frame fills and its guides measure the mean, RMS and SD, so students compare the two types of distance. > [Text 2] The centred copies drop in sequence and their new feature values return beside the complete frame, so students see which measurement changed. > [Remember] Both windows replay together and the spread arrows stay equal, so students connect zero mean with the RMS and SD equality.
Data: synthetic: shared D and its +4 variant
Why here: The before and after plots let one operation explain which measurements move and which stay.
Talk: RMS² equals mean² plus SD². | Seven zero crossings return here, and peak-to-peak stays four. | Removing a single constant cannot remove a baseline that bends or drifts.

## 128. `drift-remains` topic 7, method, 1.4 min (ends at 182.6)
**Subtracting a constant can leave a drifting baseline.**
Text: A mean-centred baseline can still slope. / Use a reference to decide whether the slow change belongs to the signal.
Labels: Original baseline / After centring / Illustration
Remember: Mean removal corrects a constant baseline shift. It cannot flatten drift.
Screen: Two unnumbered running strips with an amber sloping baseline and blue zigzag. Moves: both traces scroll left at an even pace while the centred copy shifts down as a whole.
Steps: [Text 1] The copy moves downward while the strip advances, so students watch the sloping baseline survive the shift. > [Text 2] A reference cursor traverses both strips in time alignment so students compare the remaining slope before treating it as drift. > [Remember] The strips keep running at the same slope, showing why level subtraction alone leaves a trend.
Data: illustration: schematic drift and mean removal, no numbers
Why here: Students see why a centred record can still be misleading if its baseline changes over time.
Talk: The mean can become zero even though a slope persists. | Removing a slope can erase a genuine process trend. | Use an independent reference or process knowledge when available.

## 129. `why-combine` topic 7, why, 1.15 min (ends at 183.75)
**Why combine measures? Gear tests used vibration and oil evidence.**
Text: NASA Glenn fatigue tests detected gear pitting better by combining two vibration measures with oil particle counts. / Combining measures lets different observations inform the same check.
Labels: Vibration measures / Oil particles / Schematic
Screen: Schematic NASA Glenn gear rig and circulating oil loop beside a fixed report annotation. Moves: the gears counterrotate at a steady pace and oil flows clockwise around the return loop.
Steps: [Text 1] Meshing teeth turn as oil circulates, so students see where the two technologies made observations. > [Text 2] Both flows continue alongside the fixed finding, so students see why combining observations can help assess gear damage.
Data: E58; NASA Glenn test rig finding
Why here: Independent evidence and several signal descriptors can jointly support a decision.
Talk: Two of the inputs were kurtosis-like vibration summaries. | Oil debris is a different measurement. | The result is specific to the reported gear tests.

## 130. `cook-several-tastes` topic 7, analogy, 1.15 min (ends at 184.9)
**A cook checks taste and texture before changing a recipe.**
Text: Each test answers a separate question.
Labels: Taste / Texture / Decision
Remember: Use more than one measure when each reveals a different part of the same problem.
Screen: Cook at counter with spoon and fork over samples from the same pot. Moves: the spoon lifts to the cook at a steady hand pace while the fork descends slowly into the food.
Steps: [Text 1] The cook raises the spoon then presses the fork as the sample deforms, so students see how each action tests a different property. > [Remember] The fork releases and the cook repeats the two motions, so students understand why the decision uses both observations.
Data: illustration
Why here: Taste and texture stand for different measurements, and the note tray holds their combined judgment. A motor decision also needs the original signal.
Talk: Different tests tell the cook different things. | Agreement can strengthen a reading, but similar outcomes can have different causes. | A motor trace gives a record of exactly when a pattern occurred.

## 131. `pattern-definition` topic 7, definition, 1.65 min (ends at 186.55)
**A diagnostic pattern compares several features with a healthy baseline.**
Text: Ratio to healthy = value now ÷ healthy value. / Early fault: RMS 2.28 ÷ 1.81 = 1.3. K 8.3 ÷ 2.97 = 2.8. Crest factor 7.2 ÷ 3.5, about 2.
Labels: RMS / K / Crest factor / Healthy = 1
Remember: Read which features moved together, relative to the same machine when healthy.
Screen: Healthy and early traces feed matched complete windows above ratio bars from 0 to 3, with eight balls in each bearing. Moves: slowed 30 times, both shafts turn clockwise about once every two seconds and their cages turn at 0.42 shaft speed while their recorders feed left together.
Steps: [Text 1] Both complete windows send their three features to matched healthy and early positions, so students see the need for a reference per feature. > At a notch pass the early waveform rings down while the healthy shaft rolls smoothly, so students can relate the traces to their ratios. > [Text 2] After the full replay the paired values move into the divisions and their results extend three bars from zero, making the different changes visible. > [Remember] The bearings keep turning through the next replay and the ratios recompute only at a complete frame.
Data: synthetic: shared healthy and early-fault motor records
Why here: Dividing by the healthy value puts features with different units on one axis, so students see a shape rather than three unrelated numbers.
Talk: RMS has a unit; K and crest factor have none. The ratios can share one axis. | The level hardly moved, while the two impact measures at least doubled. | These are simulated records. The ratios are no alarm limits.

## 132. `diagnostic-pattern-first` topic 7, signal, 1.85 min (ends at 188.4)
**Early impacts and one glitch can share a pattern of rising ratios.**
Text: Healthy: baseline. Early fault: RMS modestly up, K and crest factor up. / One glitch: RMS nearly steady, K and crest factor up. Check the waveform.
Labels: Healthy / Early impacts / One glitch
Remember: A combined pattern can guide inspection even when the summary numbers cannot separate two causes.
Screen: Three aligned 1 s windows on ±26 m/s² with healthy, early-impact and glitch recordings. Moves: slowed 30 times, shafts turn clockwise at the same steady pace while new samples advance together at the scope edge.
Steps: [Text 1] Both bearing cages keep rolling as repeated notch passes start the early ring-downs, and students compare the completed feature changes with the healthy baseline. > [Text 2] The glitch recorder draws one tall sample as its unnotched bearing turns normally, so students distinguish the similar pattern of numbers from a repeating event. > [Remember] The three streams continue across aligned windows, so students can compare persistence in the raw record.
Data: synthetic: shared healthy, early and glitch motor records
Why here: The visual distinguishes two mechanisms that could look alike in an alarm table.
Talk: Healthy here means the simulated baseline. | Early impacts produce a modest RMS increase relative to the larger K and crest factor changes. | The repeated events and one isolated spike differ in the waveform.

## 133. `diagnostic-pattern-last` topic 7, signal, 1.75 min (ends at 190.15)
**Clipping and late damage can both lower shape indicators.**
Text: Clipped: K and crest factor fall against the true record. / Late damage: RMS rises, K returns near 3.
Labels: Clipped versus true / Late versus early / Matched axes
Remember: When shape indicators fall, check which baseline they are compared with and whether the recorder clipped.
Screen: Paired strong and clipped impact scopes and paired early and late scopes, with matched scale within each pair. Moves: slowed 30 times, bearings turn clockwise at the same rate while the four aligned recordings scroll left.
Steps: [Text 1] Each ball pass feeds both strong and clipped scopes, and the capped copy meets the rails as students compare the completed feature changes. > [Text 2] The late bearing’s broad rough track keeps rolling while broadband variation passes its cursor, so students see why K near three can coexist with rising RMS. > [Remember] The two pairs replay without changing speed, so students compare the different mechanisms behind lower shape values.
Data: synthetic: shared strong, clipped, early and late motor simulations
Why here: Completes the five-row pattern over two readable parts while preserving what each row compares.
Talk: Clipped values are compared with the same strong trace before capping. | Late values are compared with earlier fault behaviour. | The next question is whether we can limit comparisons to matching process steps.

## 134. `why-step-summary` topic 7, why, 1.2 min (ends at 191.35)
**Why learn step summaries? Wafer models gained from different trace views.**
Text: In 114,774 wafers, whole-trace measures improved tested size estimates over the fab’s existing measures. / The combined set performed best. / A phase summary describes behaviour that a whole-trace measure may hide.
Labels: 114,774 wafers / Existing / Whole trace / Combined / Schematic
Screen: Schematic fab with wafer carrier on a process line and the reported feature comparison beside it. Moves: the carrier travels left to right at constant speed while an unscaled trace cursor sweeps right.
Steps: [Text 1] The carrier advances under the process heads while the cursor traverses the strip, so students locate the trace in production. > [Text 2] The carrier continues and the trace sweeps across another section, so students read the comparison of feature sets as a fixed result. > [Text 3] The cursor advances across the moving carrier’s schematic recording, so students see why different spans can describe different properties.
Data: E7; whole-trace and fab feature comparison; specific step slope is our example
Why here: The case supports using multiple trace views and makes the step-based teaching example a complementary choice.
Talk: The paper tested automatically generated whole-trace features against the fab’s existing set. | The reported gain belongs to those tested feature sets. | A slope within one phase is our teaching link.

## 135. `recipe-stages` topic 7, analogy, 1.05 min (ends at 192.4)
**The same soup recipe has different jobs at different stages.**
Text: Heating, holding and cooling call for different observations.
Labels: Heat / Hold / Cool
Remember: Summarise each process step according to what should happen during that step.
Screen: One pot moves from hob to resting stand and cooling rack. Moves: steam rises briskly during heating, steadies during holding and thins gradually on the rack.
Steps: [Text 1] Bubbles rise while the pot heats, then steam streams more evenly during holding and weakens on the cooling rack, so students distinguish the three phases. > [Remember] The pot makes the route again and the steam changes with its position, so students see why the same observation can mean different things by phase.
Data: illustration
Why here: Recipe stages map to machine phases, the arrows stand for trends and the shifted pot maps to one product’s progression.
Talk: A single average for the whole recipe can miss the heating speed. | Known process boundaries help give a number a purpose. | A real controller may begin and end each step at logged times.

## 136. `step-summary-definition` topic 7, definition, 1.65 min (ends at 194.05)
**A step summary describes one named phase of a process.**
Text: For a ramp, slope = change ÷ elapsed time. / From 2 to 6 m/s² in 2 s: slope = 2 m/s³.
Labels: Step start / Step end / Acceleration m/s² / Time s
Remember: Choose a summary whose meaning matches the process phase, such as a slope for a ramp.
Screen: Three-phase teaching trace on 0–6 s and 0–7 m/s² with the ramp bounded separately. Moves: a bright point draws the trace left to right at a steady time rate while the ramp window bracket tracks the phase.
Steps: The point climbs through the first phase and levels on the hold, so students identify the interval described by one summary. > [Text 1] The two ramp endpoints send their height difference and elapsed time into the division while the point draws the hold. > [Text 2] The worked slope returns as a guide along the ramp while the point moves down the cooling phase. > [Remember] The point replays through the three phases and the slope attaches only to the selected ramp.
Data: synthetic: assigned three-phase acceleration process
Why here: Boundary-tied arithmetic gives each result meaning within its process phase.
Talk: Here the ramp is linear, so endpoint slope suffices. | For a noisy or nonlinear ramp, choose and state an appropriate estimator. | For a stable hold, mean or spread may be more useful.

## 137. `recipe-signal` topic 7, signal, 1.4 min (ends at 195.45)
**A slower ramp can hide behind the same hold level.**
Text: Hold mean: 6 m/s² in both runs. / Rise: 2 m/s³ over 2 s or 1 m/s³ over 4 s.
Labels: Time s / Acceleration m/s² / Hold stage
Remember: A hold summary alone can miss a change elsewhere in the recipe.
Screen: Two 0–8 s traces at 0–7 m/s², with ramp and hold windows and live phase feature values. Moves: paired cursors draw steadily right while their slopes climb at different rates.
Steps: [Text 1] Both running points settle at the same held height and their hold windows calculate the same mean, so students see why that summary agrees. > [Text 2] The two ramps redraw on replay and send their changes and durations into separate slope calculations, so students see what differs. > [Remember] Both cursors resume the replay with the phase windows updating, so students can compare timing independently of level.
Data: synthetic: two invented process recipes
Why here: This isolates a difference in ramp time that a hold average would conceal.
Talk: Both holds stay at the same value for two seconds. | Only the elapsed time of the rise changes here. | Keeping the boundaries makes such comparisons interpretable across runs.

## 138. `why-on-sensor` topic 7, why, 1.15 min (ends at 196.6)
**Why use features on a sensor? One chip can wake its host.**
Text: An ST motion sensor calculates several window statistics inside the chip. / A decision tree can wake the processor. / A feature lets the sensor make a compact decision from a window.
Labels: Motion sensor / Decision tree / Host processor / Schematic
Screen: Schematic sensor board moving with a vibrating mount beside the fixed application-note diagram. Moves: the mount oscillates about its centre at a steady illustrative pace and an unscaled cursor advances right.
Steps: [Text 1] The sensor rides the mount as the cursor crosses a schematic window, so students locate where the chip gets its samples. > [Text 2] The mount keeps oscillating while the block diagram shows the available route to the processor, so students see how a chip can act on a summary. > [Text 3] The trace continues as the mount moves, showing why a small decision can start close to the sensor.
Data: E3; AN5392 feature table and application note
Why here: The named device shows why small summaries are useful even when the whole record cannot move to a larger processor.
Talk: The note lists mean, variance, energy, peak-to-peak and crossings among available measures. | The feature block runs inside the chip. | The application note gives no recognition accuracy here.

## 139. `concise-handover` topic 7, analogy, 1.1 min (ends at 197.7)
**A short handover note can prompt a call.**
Text: The receiver keeps a larger record for follow-up.
Labels: Short note / Large notebook / Call
Remember: A compact description can trigger a larger system to inspect the original evidence.
Screen: Two workers at a shared station, a notebook and a desk phone. Moves: one worker walks to the desk at a steady pace while the receiver flips through the larger notebook.
Steps: [Text 1] The worker walks up with the short handover and the receiver lifts the handset, so students see the small input can prompt action. > [Remember] The receiver turns pages in the larger notebook while staying at the desk, so students see where follow-up detail comes from.
Data: illustration
Why here: The notebook is a waveform and the card its computed summaries. The phone maps to waking another processor.
Talk: The card is smaller than the full notebook. | It carries selected details only. | A real embedded system must decide when it can keep or retrieve raw samples.

## 140. `on-device-rule` topic 7, definition, 1.55 min (ends at 199.25)
**A decision tree routes a feature through a sequence of comparisons.**
Text: Teaching rule: RMS above 2 m/s² takes the review branch. / RMS 2.28 m/s² takes that branch.
Labels: Feature input / Review / Routine
Remember: A tree turns measured values into a sequence of comparisons whose thresholds need validation.
Screen: Running early-fault scope, complete-frame RMS and one comparison gate branching to routine or review. Moves: new samples feed left steadily and the gate pointer pivots with each completed window value.
Steps: Incoming samples advance into the frame and their summary moves toward the gate, so students see what the tree compares. > [Text 1] A pointer rises past the teaching threshold and sweeps into the review branch, so students follow the comparison path. > [Text 2] The completed early RMS travels into the gate as the trace replays, and the pointer repeats the worked route. > [Remember] The scope keeps feeding and the gate accepts the next complete summary, so students connect the branch with the chosen feature and threshold.
Data: synthetic: illustrative one-threshold tree with shared early RMS, not a validated alarm
Why here: A visible node gives a concrete definition of a decision tree without assigning chip accuracy.
Talk: A real tree can repeat the comparisons on different measurements. | This threshold is only a teaching number. | Review means get more evidence, not declare a fault.

## 141. `embedded-signal` topic 7, signal, 1.5 min (ends at 200.75)
**On-device summaries can select a window for review.**
Text: Healthy RMS 1.81 follows routine. Early-fault RMS 2.28 triggers review under the teaching rule.
Labels: Acceleration m/s² / Time s / Decision input
Remember: A compact on-device result can trigger inspection without establishing a diagnosis.
Screen: Healthy and early recordings on identical 1 s and ±18 m/s² scopes above the teaching gate, with eight balls per bearing. Moves: slowed 30 times, both shafts turn clockwise about once in two seconds, each cage advances at 0.42 shaft speed and both scopes feed left in lockstep.
Steps: [Text 1] The healthy bearing rolls without a notch and balls passing the early notch start a ring-down every 200 samples, after which full-window RMS sends each result down its teaching branch. > [Remember] Both streams advance past the matched windows as the next ring-down begins at a notch pass, so students see how an event affects the input to the teaching rule.
Data: synthetic: shared motor records and illustrative gate
Why here: The signal-to-decision chain shows what information is reduced and what still needs access.
Talk: The two results differ under the invented threshold. | The real sensor example used several statistics. | When a rule triggers, retain enough raw signal for later investigation if the system allows.

## 142. `why-motor-case` topic 7, why, 1.15 min (ends at 201.9)
**Why compare motor traces? A test rig records known conditions.**
Text: Ottawa researchers recorded vibration and sound for a healthy electric motor and seven kinds of motor faults on one rig. / Known conditions let us compare traces before interpreting a new recording.
Labels: One test rig / Seven fault kinds / Schematic
Screen: Schematic Ottawa test-rig outline with an unscaled pair of recording cursors and fixed dataset description. Moves: the test motor shaft turns clockwise at a steady illustrated pace as both cursors sweep right.
Steps: [Text 1] The test shaft turns while the two recording cursors advance, so students identify the dataset as captured vibration and sound. > [Text 2] The shaft continues to turn beside the fixed condition names, so students see how recordings with known conditions support comparison.
Data: E43; dataset description only
Why here: Known conditions give a basis for comparison, which our subsequent motor example illustrates using separate simulated data.
Talk: The recordings include multiple loads and speed conditions. | The dataset reports no diagnosis or derived results here. | The following motor comparison uses teaching simulations, not those recordings.

## 143. `bearing-mechanism` topic 7, analogy, 1.55 min (ends at 203.45)
**A wheel passing a notch makes one repeated disturbance.**
Text: Each wheel reaches the same fixed notch in turn.
Labels: Fixed notch / Moving wheels / Schematic
Remember: Repeated encounters with one defect can generate repeated short impacts.
Screen: Eight model wheels on circular track with a fixed notch at six o’clock, before the scope is introduced. Moves: the wheel carrier turns clockwise steadily and each wheel rolls briefly down and up at the fixed notch.
Steps: [Text 1] One wheel rolls into and climbs out of the notch, and the next wheel approaches on the same path, so students see the disturbance recur in one place. > [Remember] The carrier keeps turning until the next wheel repeats the motion, showing why spacing follows wheel passes.
Data: illustration: wheel-on-track model for the bearing cross-section
Why here: The moving wheels map to rolling elements, the fixed track to the outer race and each notch passage to a possible impulsive disturbance.
Talk: The same notch can produce several impacts as wheels pass it. | A real bearing transfers force through its housing to the sensor. | Impacts might have other sources, even if they repeat.

## 144. `matched-motor-comparison` topic 7, definition, 1.75 min (ends at 205.2)
**A fair motor comparison holds the window and clock constant.**
Text: Compare RMS, K and crest factor over 10,000 samples at 10 kHz. / Example: 10,000 ÷ 10,000/s = 1 s per record.
Labels: Same window / Same sample rate / Three summaries
Remember: Matched windows and sample clocks make feature comparisons easier to interpret.
Screen: Three aligned recorders and window brackets under a shared sample clock. Moves: healthy, early and clipped samples feed left in lockstep at one shared slowed display cadence.
Steps: [Text 1] The three streams fill equivalent trailing frames together, so students see what makes the comparison fair. > [Text 2] As the next samples feed, the filled frames send their count and rate into the duration division and the result lands on their common time bounds. > [Remember] The traces restart together with the same rate and bracket lengths, so students see how stop and start are matched.
Data: synthetic: acquisition settings for shared motor cases
Why here: This definition of the comparison setup keeps window choices from masquerading as differences in motor behaviour.
Talk: Use the same sample rate and duration for all three simulated cases. | RMS uses m/s². K and crest factor have no unit. | A capped recorder changes the observed values even at matched settings.

## 145. `motor-numbers-first` topic 7, signal, 1.8 min (ends at 207)
**The three motor records suggest different first impressions.**
Text: RMS / K / crest factor / Healthy: 1.81 / 2.97 / 3.5. Early fault: 2.28 / 8.3 / 7.2. / Clipped strong impacts: 2.36 / 3.7 / 2.5.
Labels: RMS in m/s² / Simulated records
Remember: Three numbers can guide attention but cannot resolve whether a low ratio reflects missing peaks.
Screen: Three rolling recorders with complete-window feature readouts in front and low-contrast waveforms behind. Moves: all traces feed steadily left in sync while their complete-window summaries track the selection.
Steps: [Text 1] Each trace feeds its bracket and sends RMS, K and crest factor into the three readout positions, so students identify which features are compared. > [Text 2] The healthy and early traces continue in parallel and their full frames return distinct values, so students compare peak prominence and level. > [Text 3] The capped samples keep travelling through the third scope and its full frame returns the lower shape values. > [Remember] All three recorders replay at the same pace, so students can hold their first impressions until they inspect the raw shapes.
Data: synthetic: shared healthy, early and clipped strong-impact simulation
Why here: Showing numbers before waveform creates a real comparison to revisit in the next scene.
Talk: The early result suggests sparse shocks relative to baseline. | The clipped result has the lowest crest factor of these three. | The decision still requires the raw trace and the sensor’s range.

## 146. `motor-waveform-reveal` topic 7, signal, 2.3 min (ends at 209.3)
**The waveform reveals repeated impacts and capped samples.**
Text: Early: repeated ring-downs. Clipped: samples hit ±6 m/s² rails. / Before clipping: RMS 4.37, K 30.0, crest factor 9.0.
Labels: Time s / Acceleration m/s² / Rails ±6 m/s² / Simulated
Remember: Check repeated burst timing and rail plateaus before interpreting a motor’s feature pattern.
Screen: Fixed outer race at left with eight steel balls, dashed cage and shaft. At right three aligned 0–1 s scopes on ±18 m/s² and a matched true/capped ±40 m/s² inset. Moves: slowed 30 times, the shaft turns clockwise once in about two seconds, the cage at 0.42 shaft speed, and all scopes feed left in sample lockstep.
Steps: The unnotched bearing rolls at the same pace as the later cases while its recorder feeds new points, so students see the baseline motion. > [Text 1] Align the first notch pass to sample 50; each succeeding ball reaches six o’clock 200 samples later and starts the ring-down, with the clipped view meeting its rails. Students see the same event timing. > [Text 2] The matched inset feeds a full-height ring-down and its capped copy together, and true-record features return beside the plot after the complete frame. > [Remember] The cage keeps rolling and the next notch pass sends both waveforms forward, so students connect repeated contact and rail flattening.
Slider: Case selector: healthy, early fault, clipped strong impacts; start healthy
Data: synthetic: shared healthy, early, strong and clipped signals; schematic bearing driven by simulation event indices
Why here: The mechanism gives meaning to repeat timing, and matched views identify the measurement ceiling as an effect distinct from mild vibration.
Talk: The movement illustrates an outer-race spall. Synchronise to the simulated events rather than infer a real shaft speed. | The first panel gives a baseline. The second shows repeated bursts. | The third contains much stronger simulated impacts than its observed peaks disclose.

## 147. `motor-decision` topic 7, limits, 1.7 min (ends at 211)
**Choose a different next step for each simulated record.**
Text: Healthy: continue routine monitoring. / Early impacts: inspect and confirm the repeated events. / Clipped: remeasure with suitable range.
Labels: Same settings / Next measurement / Cause still open
Remember: A feature pattern starts an investigation. A valid measurement and independent context support the diagnosis.
Screen: Three matched replay strips with eight-ball cross-sections and a separate next-measurement note beside each. Moves: slowed 30 times, the shafts turn clockwise at the same steady rate and the traces scroll left together.
Steps: [Text 1] The healthy shaft and cage roll smoothly as its scope feeds without repeated impacts, so students can link this example to routine monitoring. > [Text 2] The early cage sends a ball across the fixed notch and the oscilloscope draws the matching ring-down, so students see what to inspect. > [Text 3] The clipped cage sends the next ball across the notch as its waveform meets the rails, so students see what range limits their reading. > [Remember] All three bearings keep turning and their traces keep running left; the clipped trace stays flat at its rails on every pass, so students see that one record needs a new measurement before any judgment.
Data: synthetic: decisions for the simulated teaching examples
Why here: The visible actions are proportional to the evidence and finish the case without asserting a fault location or severity.
Talk: A repeated burst justifies investigation, not a confirmed fault source or remaining life estimate. | The capped record cannot recover its unseen peaks. | Take a valid new record before comparing the capped example with the others.

## 148. `limits-outline` topic 8, outline, 1 min (ends at 212)
**Limits**
Text: A number can hide timing, lose an event to averaging or change when operating conditions change.
Screen: Blue outline on final warning card. All cards full opacity, with the active card outlined in a dark stroke.
Steps: Open the final card to show a trace beside an unchanged number tile.
Data: illustration
Why here: The final topic identifies distinct mechanisms that can create reassuring but misleading summaries.
Talk: Start with late damage and falling ratios. | Then test what survives shuffling or a new machine. | End with the effect of averaging and noise.

## 149. `why-late-damage` topic 8, why, 1.2 min (ends at 213.2)
**Why learn about late damage? A falling number need not mean recovery.**
Text: In tests on three bearings run to failure, kurtosis jumped at the first fault and became unreliable as damage grew. / RMS grew steadily. / A falling kurtosis can coexist with rising vibration levels.
Labels: First fault / Damage progresses / Schematic
Screen: Schematic bearings on a lab rig beside the reported qualitative findings. Moves: the three shafts revolve clockwise at constant illustrative speed with no change to the pictured condition.
Steps: [Text 1] The rig turns steadily as students read how kurtosis behaved in the three reported tests. > [Text 2] The shafts keep revolving as students compare the separate finding for RMS. > [Text 3] The rig continues turning while the two findings stay side by side, so students can see why a falling K needs context.
Data: E5; three lab bearings, qualitative findings
Why here: A laboratory progression motivates checking other measures when the first alarm measure falls or behaves inconsistently.
Talk: The source describes worsening damage through run-to-failure tests. | The downturn shape in our next example is simulated. | The reported RMS first-defect sensitivity was limited.

## 150. `occasional-to-steady` topic 8, analogy, 1.1 min (ends at 214.3)
**One loud knock can stand out more than constant rumbling.**
Text: The continuing disturbance can be stronger overall.
Labels: Single knock / Continuous rattle
Remember: A less exceptional-looking peak can coexist with a higher overall vibration level.
Screen: Two loose panels on separate stands, one struck intermittently and the other shaken continuously. Moves: the first rebounds abruptly then settles while the second rattles at an even pace.
Steps: [Text 1] The first panel jumps once while the second shakes through many smaller motions, so students compare a conspicuous knock with continuing disturbance. > [Remember] The first settles between strikes as the second keeps rattling, so students see why a more persistent motion can raise overall level.
Data: illustration
Why here: Sparse knock icons map to rare large departures, and the dense strip to broadly spread vibration. No physical damage is diagnosed from sound.
Talk: Rarity and overall strength are two separate comparisons. | The analogy uses visible marks to represent disturbances. | A real bearing trend can take other paths.

## 151. `relative-peak-definition` topic 8, definition, 1.45 min (ends at 215.75)
**A peak can grow while its ratio to RMS falls.**
Text: Example: 4 ÷ 1 = 4. Raise peak to 6 and RMS to 3: 6 ÷ 3 = 2. / Both inputs use m/s².
Labels: Peak / RMS
Remember: A falling crest factor can reflect a growing RMS denominator rather than a smaller peak.
Screen: Two teaching configurations on a shared 0–6 m/s² ruler, with separate peak and RMS guides above ratio fractions. Moves: the amber peak and blue level markers climb upward at different display rates between the two positions.
Steps: [Text 1] The guides extend to their first heights and send the two inputs into the first division, then extend to their next heights and supply the lower ratio. > [Text 2] The guides continue through another comparison sweep, so students see both inputs share the same acceleration unit. > [Remember] The ratio pointer turns downward as the level guide grows proportionally more, connecting the arithmetic to the moving heights.
Data: synthetic: ratios from assigned teaching values
Why here: A hand calculation shows how a higher denominator can more than offset a higher numerator.
Talk: These values illustrate a ratio, not a bearing record. | Late damage can make strong fluctuations more common. | Interpret the trend using both level and waveform.

## 152. `late-vibration-signal` topic 8, signal, 1.85 min (ends at 217.6)
**A late vibration record can have high RMS and K near three.**
Text: Early: RMS 2.28, K 8.3, crest factor 7.2. / Late: RMS 6.05, K 2.98, crest factor 4.0.
Labels: RMS in m/s² / Time s / Early / Late
Remember: A falling kurtosis does not show recovery when the trace and overall level still indicate worsening vibration.
Screen: Early and late synthetic traces on 0–1 s and ±26 m/s² with matched ten-thousand-sample frames. The early eight-ball bearing shows a notch and the late bearing a broad rough track. Moves: slowed 30 times, both shafts turn clockwise about once every two seconds, their cages turn at 0.42 shaft speed and both recorders feed left in sync.
Steps: [Text 1] The early cage carries each ball past the six-o’clock notch about every 0.6 display seconds, each pass starting the matching ring-down; students read the full-window results. > [Text 2] The late cage rolls over a broad rough track while higher broadband vibration feeds the scope, so students see why higher RMS can coexist with K near three. > [Remember] Both traces advance at matched speed, so students compare isolated arrivals with the broader late variation.
Data: synthetic: shared early fault and late broadband damage examples
Why here: The comparison overturns the inference that lower K always signals improvement.
Talk: In late damage the large swings can be spread throughout the window. | These are simulated examples, not one bearing’s measured history. | K near three does not establish a healthy bearing.

## 153. `why-order-blind` topic 8, why, 1.1 min (ends at 218.7)
**Why learn order blindness? Shuffled heartbeats kept the same histogram.**
Text: Researchers shuffled recorded beat intervals in a 1993 study. / Counts stayed identical, while measures that use order changed substantially. / Use order-sensitive measures when timing or sequence matters.
Labels: Same counts / Different order / Schematic
Screen: Unscaled schematic heartbeat interval strip feeding a histogram and a rearrangement lane. Moves: interval marks travel right at a steady cadence and copies arc between positions without changing lengths.
Steps: [Text 1] The schematic interval marks feed forward and exchange positions, so students identify the operation applied to the recorded intervals. > [Text 2] The copies come down in their new order but still contribute to the same bins, so students see what survives the shuffle. > [Text 3] The reordered strip continues feeding while its spacing differs, helping students choose a measure that uses order.
Data: E60; documented shuffle experiment
Why here: A real shuffle tests precisely which properties survive a change in order.
Talk: The interval list had the same values after shuffling. | Sequence measures answer a different question from counts. | Part 6 brings the frequencies, which depend on how changes are arranged over time.

## 154. `mixed-up-sentence` topic 8, analogy, 1.05 min (ends at 219.75)
**The same words can tell a different story in a different order.**
Text: Every word tile stays in the set.
Labels: Original order / Reordered words
Remember: Sample values and sample order are distinct. A count by value keeps only the first.
Screen: Two short animated chases bracket the same caption pieces, DOG, CHASES and CAT. Moves: the first animal runs left to right at a steady pace and the other follows, then the animals exchange roles for a second chase.
Steps: [Text 1] A cat runs first and the dog follows, then the dog runs first and the cat follows, so students see the same characters produce different events. > [Remember] The animals replay both chases at the same pace while the captions track who leads, so students see why the word inventory cannot tell the story.
Data: illustration
Why here: The same words and characters stand for the same sample values. Switching the order changes the relationship between them without adding anything.
Talk: Both sentences use the same three words. | Who chases whom changes. | The counts alone cannot preserve the original order.

## 155. `order-blind-definition` topic 8, definition, 1.45 min (ends at 221.2)
**An order-blind measure survives every rearrangement of the samples.**
Text: For 0, 2, −2, the mean is 0 and RMS is √(8 ÷ 3) in either order.
Labels: Same values / Mean / Squared-sum total
Remember: A sum over individual values does not change when their order changes.
Screen: Three stems at 0, 2 and −2 above separate signed-sum and squared-sum lanes. Moves: samples feed left one per beat and exchanged copies jump horizontally to new positions at fixed heights.
Steps: [Text 1] The stems exchange positions and the signed and squared contributions travel into their totals, so students see why both results survive. > [Remember] The rearranged sequence feeds the frame again as contributions still reach the same totals, showing which information the measures leave out.
Data: synthetic: three assigned values for a permutation example
Why here: The two sums show exactly which intermediate quantities stay invariant.
Talk: RMS uses the squared sum and sample count. | Skewness and kurtosis also use the same departures after shuffling because the mean and spread remain unchanged. | Temporal alignment can still shift.

## 156. `shuffle-motor` topic 8, signal, 1.8 min (ends at 223)
**A shuffled motor trace keeps the same three summary numbers.**
Text: Early and shuffled: RMS 2.28 m/s², K 8.3, crest factor 7.2. / Repeated ring-down shapes disperse across time.
Labels: Time s / Acceleration m/s² / Early / Shuffled
Remember: RMS, kurtosis and crest factor can all miss rearrangement of the same values.
Screen: Early and seeded shuffled records on 0–1 s and ±18 m/s², with selected sample IDs and a turning notched bearing for the original. Moves: slowed 30 times, the source shaft turns clockwise about once in two seconds while the two scopes feed left and copied samples fly horizontally to new time positions.
Steps: [Text 1] A ball passes the notch, starting a ring-down that enters the source scope; its copied samples travel to different times at unchanged heights so students can track each value. > [Text 2] The early scope keeps recording in event order while the shuffled copy draws separated heights, so students compare the changed timing with matched full-window features. > [Remember] Another notch pass starts an ordered ring-down only on the source scope, showing why the reordered record loses the timing cue.
Data: synthetic: shared early record and its seeded permutation
Why here: The animation preserves values while removing their clustering, a direct counterexample to diagnosis using only these features.
Talk: The mean is unchanged as well. | This explains why a histogram cannot confirm recurrence. | Part 6 brings the frequencies. We draw no spectral result here.

## 157. `why-new-load` topic 8, why, 1.15 min (ends at 224.15)
**Why check the load? A model’s reported lead disappeared after a change.**
Text: On public bearing data, a classifier’s 1–2 point lead on statistical measures disappeared when the motor load changed. / Test feature comparisons under the operating conditions where they will be used.
Labels: Original condition / Changed load / Lead only / Schematic
Screen: Schematic motor and load fixture beside a fixed statement about the reported lead. Moves: the shaft and load coupling turn clockwise at a constant illustrated pace.
Steps: [Text 1] The shaft continues turning under the schematic load while students read the reported change in comparative lead. > [Text 2] The coupling completes another turn beside the condition annotation, so students see why the baseline needs to specify the load.
Data: E61; advantage over other models, no claim of overall accuracy loss
Why here: The condition change targets transfer rather than suggesting the classifier stopped working.
Talk: Only the small advantage was reported to disappear. | This was a bearing dataset experiment. | Compare operating conditions before treating a number as evidence of damage.

## 158. `road-surface` topic 8, analogy, 1.05 min (ends at 225.2)
**The same cart can shake more on a rougher floor.**
Text: The cart stays the same while its surroundings change.
Labels: Same cart / Smooth floor / Rough floor
Remember: A change in operating conditions can change measurements even if the machine’s health is unchanged.
Screen: Marked cart on a smooth floor that leads into a ridged surface. Moves: the wheels rotate clockwise as the cart rolls right at steady forward speed and bounces over the ridges.
Steps: [Text 1] The axle mark turns at the same pace across both floors while the chassis starts bouncing on the ridges, so students see what changed around the cart. > [Remember] The cart rolls back onto a smooth stretch as its bounce settles, so students can relate the vibration to the surface.
Data: illustration
Why here: The cart is the machine, the floor represents an operating condition and the bobbing stands for a changed measured signal.
Talk: A new environment can imitate a changed machine state. | Load and speed are possible changes in operation. | The analogy cannot predict the direction or size of shifts for a specific machine.

## 159. `condition-definition` topic 8, definition, 1.35 min (ends at 226.55)
**Comparable measurements share a stated operating condition.**
Text: Tag speed, load, machine and measurement settings. / Compare a new record with the matching baseline before judging a change.
Labels: Speed / Load / Machine / Baseline
Remember: Use a baseline for the same condition and validate separately on unseen machines.
Screen: A marked motor rig and three reference strips keyed by speed, load and measurement settings. Moves: the shaft turns clockwise at an even pace while the new record and matching reference replay together.
Steps: [Text 1] The shaft turns under its marked load and a cursor sweeps the new record, so students can tie the settings to a physical run. > [Text 2] The matching reference cursor sweeps alongside the new trace, so students see which pair can be compared. > [Remember] The synchronized cursors continue through their windows, keeping the operating labels attached to each record.
Data: illustration: operating condition comparison procedure
Why here: Matching tags operationalises how to keep a condition change out of a health comparison.
Talk: A baseline refers to a known comparison condition. | Speed and load can affect amplitude and timing. | For validation, unseen machines should be separated from training by machine, not by random windows alone.

## 160. `condition-shift-signal` topic 8, signal, 1.5 min (ends at 228.05)
**A changed amplitude can move RMS without any new impacts.**
Text: Teaching load change: D scales by 2. RMS goes from 1.58 to 3.16 m/s². / K and crest factor stay constant here.
Labels: Sample index / Acceleration m/s² / Same pattern
Remember: An RMS increase alone can reflect an operating condition change, so compare with an appropriate baseline.
Screen: D and twice D on indices 1–8 and ±4 m/s², with trailing eight-sample brackets. Moves: the two streams feed left one stem per beat while the scaled copy expands vertically about zero.
Steps: [Text 1] Each paired stem moves through the same index while the scaled tip reaches twice as far from zero, so students compare full-frame RMS. > [Text 2] The paired windows replay with proportional heights and the same standardized pattern, so both unitless shape results agree. > [Remember] Both runs replay through their windows with unchanged timing, so students see an amplitude change can happen without new events.
Data: synthetic: amplitude scaling of shared D used as an illustrative condition change
Why here: The example isolates one possible condition effect with no simulated fault added.
Talk: Real changes of load or speed can affect shape too. | Uniform positive scaling in this toy example preserves standardised shape. | A new machine warrants its own independent check.

## 161. `why-averaging` topic 8, why, 1.15 min (ends at 229.2)
**Why check averaging? Long sunlight averages understated fast changes.**
Text: Point-sensor data from six places showed that averages longer than about 1 s underestimated fast changes under broken clouds. / Use a short enough average to retain the fast changes you need.
Labels: Six locations / About 1 s / Schematic
Screen: Schematic broken clouds above point sunlight sensors and a fixed reported-duration annotation. Moves: clouds drift left to right at a steady illustrated wind speed while their shadows travel across the ground below.
Steps: [Text 1] Shadows cross the point sensors as the clouds move, so students see why the sunlight input can vary quickly. > [Text 2] Another gap between clouds moves across the scene, so students relate the moving boundary to the limitation of the longer averages.
Data: E62; point sensors and averaging finding only
Why here: A documented point-sensor example motivates preserving short events when duration is part of the decision.
Talk: The reported result concerns point sensors. | A wide solar field can smooth variation by area as well. | Our separate noise demonstration is a synthetic teaching example. | The cloud scene illustrates the study setting. The separate synthetic noise example is our classroom demonstration.

## 162. `stamp-on-stack` topic 8, analogy, 1.05 min (ends at 230.25)
**One dark page can disappear into the impression of a thick stack.**
Text: The dark page still exists when the average looks pale.
Labels: Dark page / Pale stack
Remember: Averages spread a short event over all the samples included in the calculation.
Screen: A marked page travels through a feed under a preview of the stack’s mean appearance. Moves: light pages slide in one per beat and the sampled stack thickens around the same marked page.
Steps: [Text 1] Light pages slide into the selected stack and the preview pales, so students see the fixed dark mark contribute less to the aggregate. > [Remember] The marked page slides out for inspection as the preview stays pale, so students see why the original remains useful.
Data: illustration
Why here: Pages represent samples and the preview an average. The actual sample stays intact before numerical averaging.
Talk: One mark contributes a smaller fraction when more background enters. | We draw shade as a metaphor for level. | A positive event can also be obscured by variability in the underlying trace.

## 163. `short-event-definition` topic 8, definition, 1.5 min (ends at 231.75)
**A short event’s contribution shrinks in a longer average.**
Text: One 4 m/s² sample among seven zeros gives 4 ÷ 8 = 0.5 m/s². / A four-sample frame containing the same event gives 1.00 m/s².
Labels: Sample index / Acceleration m/s²
Remember: A longer average can reduce the visible contribution of an unchanged short pulse.
Screen: Eight-stem pulse record with nested frames over 1–8 and 1–4, axis 0–4 m/s². Moves: stems feed left one per beat while the shorter bracket remains nested in the longer replay.
Steps: [Text 1] The pulse runs in and the long frame’s filled record sends one nonzero height into the sum divided by eight. > [Text 2] The short frame closes around the same pulse during replay and sends the smaller count into the division, so students see why its average is larger. > [Remember] The pulse passes both bindings again and the readouts update when their selected groups fill, so students compare dilution at equal height.
Data: synthetic: assigned isolated pulse in zero background
Why here: One held-fixed event and two divisors link averaging directly to the hidden peak.
Talk: The event contributes the same four units to both totals. | The longer denominator spreads those units thinner. | Averages describe a selected time span and do not report a local maximum.

## 164. `noise-hides-event` topic 8, before_after, 1.75 min (ends at 233.5)
**A weak event can blend into background variation.**
Text: Clean trace: one 1 m/s² event at sample 4. / Added background produces several similarly sized swings.
Labels: Sample index / Acceleration m/s² / Clean / With background
Remember: A weak pulse can be lost in background variation, even without increasing the averaging window.
Screen: Aligned clean and noisy eight-sample clips on ±1.5 m/s², with dashed index-4 alignment. Moves: samples feed left one per beat and the added background combines point by point at the noisy recorder front.
Steps: [Text 1] The clean cursor advances across sample four and draws the isolated pulse, so students locate it on the shared time base. > [Text 2] The added background draws swings of similar size and cancels the pulse height at its sample, so students see how the event can blend into the noisy clip. > [Remember] Both traces replay in sync, so students compare the original and combined signals before choosing a summary.
Data: synthetic: assigned clean pulse and background addition, independent of E62
Why here: The overlaid construction shows why known events can be hard to locate in observed data.
Talk: We know the event time here because we made the example. | A single noisy recording may not reveal that timing. | Noise can hide weak events independently of long averaging.

## 165. `visibility-limit` topic 8, limits, 1.1 min (ends at 234.6)
**Keep the time detail your decision needs.**
Text: State the shortest event that must remain visible and check the chosen summary against it.
Labels: Event duration / Summary / Raw trace
Remember: Before trusting a summary, check which events its window and measurement quality can hide.
Screen: Running recorder and adjustable summary window above a retained trace. Moves: new samples feed left evenly as the bracket closes or opens around the brief event on replay.
Steps: [Text 1] The pulse enters the selected window and the raw replay cursor retraces its duration, so students can compare which settings retain it. > [Remember] The bracket width changes while the trace keeps running, so students see whether the chosen summary follows the event they need.
Data: illustration
Why here: The closing limit ties the choice of summary to the event a student needs to detect.
Talk: A useful summary depends on the decision’s time scale. | Check whether noise is comparable to the event size. | Keep the original observations when practical.

## 166. `decision-handover` topic 0, close, 1.25 min (ends at 235.85)
**Keep the number and the evidence needed to act.**
Text: Record the number, its window and the waveform that explains it.
Labels: Number / Window settings / Original waveform
Screen: A running trace with a trailing window bracket, its feature readout and a retained copy of the selected waveform. Moves: new samples enter at the right at a steady cadence while the retained trace is replayed left to right by its cursor.
Steps: [Text 1] A large reading travels across the recorder and into the selected window, so students can follow the number back to its samples. > The replay cursor retraces the saved waveform while the live recorder keeps feeding, so students see what must accompany the number.
Data: illustration
Why here: The final image resolves the opening question in terms of what students would hand over with a measurement.
Talk: A feature earns its place by supporting a decision. | Keep what the calculation discards when it matters for that decision. | For a bearing, hand over enough evidence for someone to inspect the same event.
