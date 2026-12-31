# Sampling, Digitisation and Aliasing of 1D Signals

Topic 1: Read time records. Take-home: Keep the reading, its time and which input it came from.
Topic 2: Turn readings into codes. Take-home: The clock chooses when. The converter chooses an allowed level and stores its code.
Topic 3: Choose how often to measure. Take-home: Check the fastest desired motion, use a clock above twice its frequency and reduce unwanted fast motion before conversion.
Topic 4: Move between time grids. Take-home: A new time grid may need estimates or fewer values. Protect the slower grid before dropping points.
Topic 5: Budget the measurement. Take-home: Verify device timing and accuracy. Then budget storage, link capacity and energy.
Topic 6: Choose a setup. Take-home: Choose rate, bit depth and input filtering for the physical change you need to measure.

## 1. `cover` topic 0, cover, 1 min (ends at 1)
**Sampling, Digitisation and Aliasing of 1D Signals**
Labels: Motor motion / Stored values
Screen: A motor cross-section sits left with an accelerometer, and its sparse row of readings sits right.
Steps: Bring the motor housing into view, then send the sensor's row of readings into the recorder.
Data: illustration
Why here: From deck slide 1 and 2. Open with the split between the physical event and the record the technician can inspect.
Talk: Point to the place the probe touches. | The file is the other end of the chain. | Today's choices determine what survives the trip.

## 2. `roadmap` topic 0, roadmap, 1 min (ends at 2)
**How a signal becomes a record**
Text: Read time records / Turn readings into codes / Choose how often to measure / Move between time grids / Budget the measurement / Choose a setup
Screen: Six blue-panel cards show a clock, a staircase, two waves, a grid, a memory chip and a probe.
Steps: Reveal the six cards in order from the first clock through to the probe on the final card.
Data: illustration
Why here: New. The sequence gives students six places to locate a decision from the measurement chain.
Talk: Start with the order of the values. | Separate the time choices from the code choices. | We will make both decisions in applications.

## 3. `opening-question` topic 0, why, 1.5 min (ends at 3.5)
**Why should I learn how a signal becomes numbers?**
Text: A computer sees only the numbers we keep. / How often we measure and how finely we write values decides what we see, lose or falsely see.
Labels: Schematic
Screen: One signal enters a recorder with a clock arrow above and a value ruler beside its output.
Steps: Send a moving trace into the recorder and let individual tiles emerge into the empty file. [Text 1] > Space out the clock marks and widen the ruler divisions, holding the original trace in place. [Text 2]
Data: E1 and E2, conceptual diagram only
Why here: New. The two measurement choices form the argument that the opening reports make concrete.
Talk: The computer works with the file. | The clock determines the moments that make it into the file. | Start with the grid engineers' surprising reading.

## 4. `opening-grid` topic 0, why, 2 min (ends at 5.5)
**A 22 Hz grid oscillation looked like 8 Hz.**
Text: Dominion Energy saw about 8 Hz at 30 readings per second. / Faster records showed about 22 Hz. / Report: false frequency from slow sampling (2.3.6).
Labels: Schematic / Reported rates
Screen: Three report strips headed 30, 60 and 960 readings per second, each with room for a frequency tag.
Steps: Slide the 8 Hz tag from the report into the 30-per-second strip and hold it there. [Text 1] > Uncover the 60 and 960 strips and place a shared 22 Hz bracket over the two faster records. [Text 2] > Draw a brace between the conflicting tags and stop on the frequency discrepancy. [Text 3]
Data: E1
Why here: New. The report puts different apparent speeds on the same physical event, so students can see why the clock matters.
Talk: The source traces the oscillation to solar power plants. | The approximate numbers fit 22 − 30 = −8, with magnitude 8. | How can storing a value imprecisely also change a result?

## 5. `opening-patriot` topic 0, why, 2.5 min (ends at 8)
**A computer lost precision when it converted time.**
Text: Dhahran, 1991: after about 100 hours, the time error was 0.3433 s. / The tracking window shifted 687 m. The missile went untracked and 28 soldiers died. / Report: computer rounding during time conversion (2.2.4, 2.2.6).
Labels: Schematic
Screen: A report timeline with date, equipment runtime and two positions on a schematic distance strip.
Steps: Move the runtime marker to about 100 hours and attach the reported time error to the conversion block. [Text 1] > Shift the tracking-window outline 687 m on the diagram, then hold on the written report finding. [Text 2] > Place the remark beside the computer conversion block and dim the timeline around it. [Text 3]
Data: E2
Why here: New. This report connects numerical precision to a consequence while keeping the calculation in its actual setting.
Talk: The report describes lost precision inside the weapons control computer. It names no fault of an ADC. | Stay with the tracking diagram and state the deaths soberly. | Can a team ever gain by keeping fewer values?

## 6. `opening-balance` topic 0, why, 2 min (ends at 10)
**A balance study used fewer values with nearly the same result.**
Text: Eight motion sensors: 100 to 20 values per second. / The study used 80% less data. Training time fell 67.7% and mean accuracy fell 0.2%. / Study: choosing rate and storage (2.3.1, 2.5).
Labels: Schematic
Screen: Two report columns carry the original and reduced rates, with three labelled change bars beneath them.
Steps: Move the 100 and 20 tags to paired columns and draw the rate arrow between them. [Text 1] > Extend separate bars to the reported changes and keep their units beside each endpoint. [Text 2] > Underline the rate change and the data bar together while the other results stay visible. [Text 3]
Data: E3
Why here: New. The measured benefit shows why choosing a rate can matter even when the record already works.
Talk: The researchers tested one dataset and one model. | The results worsened more below 20 values per second. | What if the converter already handles the filter?

## 7. `opening-built-in` topic 0, why, 1.5 min (ends at 11.5)
**The chip filters for me. Why learn it?**
Text: Texas Instruments builds the protection into one audio converter family. / The maker says this family needs no external filter. / Maker: built-in filtering (2.3.7).
Labels: Schematic
Screen: A block diagram puts a shaded protection stage inside a labelled converter case and a socket outside it.
Steps: Assemble the shaded stage inside the converter boundary and connect the path through the case. [Text 1] > Slide the empty external-filter position aside as the manufacturer's stated recommendation appears. [Text 2] > Trace the exact family boundary with a blue outline so the claim stays attached to it. [Text 3]
Data: E4
Why here: New. This is a genuine objection because the manufacturer says the chip saves design work in this case.
Talk: Read the recommendation for this particular family. | Built-in protection can be a good reason to select a part. | Which input can still defeat filtering inside some converters?

## 8. `opening-front-filter` topic 0, why, 2 min (ends at 13.5)
**A filter inside the converter can still miss a threat.**
Text: Near multiples of the internal clock, fast motion can appear slow in the data. / A simple filter at the input often suffices. / Maker: check protection before conversion (2.3.7).
Labels: Schematic / Input / Internal clock
Screen: A clock feeds a converter block. Nearby input-frequency markers sit above the block and an output band sits below.
Steps: Move one marker near a clock multiple through the conversion block into the low output band. [Text 1] > Reveal the maker's suggested input filter as a separate block, leaving the first result unchanged. [Text 2] > Trace its position before conversion and hold the low-band marker from the first path. [Text 3]
Data: E5
Why here: New. The input problem establishes the decision the engineer still needs to make after choosing an integrated device.
Talk: A digital stage receives values after the clock has acted. | The maker says a simple resistor and capacitor often suffice here. | Now follow what each stored reading tells us.

## 9. `time-outline` topic 1, outline, 1 min (ends at 14.5)
**Read time records**
Text: Keep the reading, its time and which input it came from.
Screen: Show the clock card at full strength with a row of ink dots. Tint later cards to 40%.
Steps: Widen the clock card to show the time and value columns while keeping the six-card outline visible.
Data: illustration
Why here: New. The outline makes the clock and the source of each number part of the record from the start.
Talk: Think about what one row has to carry. | A list in order is useful. | We will see when we need actual clock readings too.

## 10. `time-why` topic 1, why, 1.5 min (ends at 16)
**Why learn time-domain representation? Apollo 13 sent a last pressure.**
Text: Oxygen tank 2 reported 995.7 psia at 55:54:52.703. / Telemetry was then lost for 1.8 seconds. / The time ties the reading to the event sequence.
Labels: Schematic / Mission clock
Screen: Show a report strip with a single reported dot and a separate bracket for the reported communications loss.
Steps: Carry the pressure slip to its clock position and stamp the mission time beneath the point. [Text 1] > Open the communications-loss bracket on a separate row so it cannot be mistaken for measured pressure. [Text 2] > Draw a vertical guide from the clock to the pressure slip and hold the other spaces empty. [Text 3]
Data: E6
Why here: New. One reported value becomes useful in an investigation when its position in the sequence is known.
Talk: Psia means pressure relative to vacuum, in pounds per square inch. | The timeline excerpt gives individual events. | Leave the spaces between reported values empty.

## 11. `plant-log` topic 1, analogy, 1.5 min (ends at 17.5)
**A plant notebook shows growth across days.**
Remember: Time series keep readings in the order they were taken.
Screen: On an open notebook show three dated slots and a plant whose changing height is marked against a ruler.
Steps: Open the book to the empty slots, with the plant on the left and the ruler beside its pot. > Write three ruler slips on their matching days and slide their copies into increasing order along a shelf. [Remember]
Data: illustration
Why here: New. Plant height is the value, the date is its time and the row of slips is the record.
Talk: Ask what one height tells us about growth. | Read the down-page order aloud. | A real recorder can record many values within one second.

## 12. `time-series` topic 1, definition, 1.5 min (ends at 19)
**A time series keeps values in time order.**
Text: Three readings: 2, 4 and 3 V on days 1, 2 and 3.
Labels: Day / Voltage (V)
Remember: Keep the order even when a later reading is smaller.
Screen: Three numbered rows keep date and voltage side by side.
Steps: Drop the dated voltage slips into the two-column record, one row for each day in order. [Text 1] > Guide the eye down the day column and circle the lower third value without moving the row. [Remember]
Data: Teaching values, simulated voltages
Why here: New. The last value falls, so students distinguish chronological order from sorting by height.
Talk: Each day has one value in this example. | Real series can have many thousands of rows. | Put the same rows on a graph next.

## 13. `time-domain` topic 1, definition, 2 min (ends at 21)
**The time domain places time along the horizontal axis.**
Text: Each point pairs a time with its value. / At day 2, the value is 4 V.
Labels: Day / Voltage (V)
Remember: Read across for when and up for how much.
Screen: A blank day 1–3 by 0–5 V graph stands beside the three rows from the notebook.
Steps: Send rails from the second row's day and voltage cells to their matching ticks. [Text 1] > Drop the 4 V point at their crossing, then add the other two as separate blue circles. [Text 2] [Remember]
Data: Teaching voltages 2, 4, 3 V
Why here: New. Mapping one row onto two axes makes the time-domain view readable as a measurement.
Talk: Trace the two guides to the dot. | The chart encodes all the rows supplied. | A connected line would require a rule about the spaces.

## 14. `record-signal` topic 1, signal, 1.5 min (ends at 22.5)
**A voltage record shows when a value changed.**
Text: The largest of these three readings occurred on day 2.
Labels: Day / Voltage (V)
Remember: The largest observed point is the largest value among readings we have.
Screen: A recorder feeds three blue dots to a 1–3 day, 0–5 V plot beside the notebook icon.
Steps: Advance the day strip one position at a time and light the stored dot at the corresponding voltage. > Rest a horizontal ruler on the highest observed dot and trace its day down to the axis. [Text 1] [Remember]
Data: Teaching voltages 2, 4, 3 V
Why here: New. The same visual coding transfers the plant record's order to a voltage and makes a safe reading of its peak.
Talk: Point to the stored values alone. | A higher value could occur between these days. | For repeating motion, look for the same phase returning.

## 15. `rope-cycle` topic 1, analogy, 1.5 min (ends at 24)
**One rope turn ends where the next starts.**
Labels: Rope overhead
Remember: A repeat has both a duration and a count over time.
Screen: A stylised jumper and rope are shown in profile with a hoop-shaped counter beside their feet.
Steps: Set the rope overhead and hold its outline as a fixed guide behind the drawing. > Rotate through one jump to the same overhead position, then advance the turn counter by one. [Remember]
Data: illustration
Why here: From deck slide 9. The rope position stands for phase, one turn for a cycle and its return for the end of one period.
Talk: Use the same position and direction to recognise a repeat. | Real jump times wander. | The next picture uses a regular repeating motion.

## 16. `cycle-measures` topic 1, definition, 2 min (ends at 26)
**Frequency counts repeats and period times one repeat.**
Text: T = period (seconds). f = frequency (Hz). / f = 1/T and T = 1/f. / T = 0.01 s gives f = 100 Hz.
Labels: Time (ms)
Remember: A shorter cycle means more cycles each second.
Screen: A repeating motor trace shows three crests on 0–30 ms and a one-second counter sits under the graph.
Steps: Carry the endpoints of one crest-to-crest gap to a brace marked T and set f beside the empty counter. [Text 1] > Move the brace into the reciprocal equation and show the one-second span filled by equal gaps. [Text 2] > Replace T with 0.01 s and return the 100 Hz tag to the motor. [Text 3] [Remember]
Data: Simulated 100 Hz motor hum
Why here: From deck slide 9. The linked measurements give the units and the repeat time before students meet the recorder clock.
Talk: One hertz means one cycle in a second. | Ten milliseconds is one hundredth of a second. | A recorder's ticks are a second, separate pattern.

## 17. `interval-why` topic 1, why, 1.5 min (ends at 27.5)
**Why learn sampling intervals? Flight recorders have prescribed gaps.**
Text: US rules list 1 s for pressure altitude. / Pitch entries give intervals of 0.5 or 0.25 s. / The required gap depends on the recorded quantity.
Labels: Schematic / Pressure altitude / Pitch
Screen: Three rows of ticks beneath a shared 0–2 s ruler carry labels from the flight-recorder table.
Steps: Snap the altitude ticks into place at whole seconds, stretching a labelled brace across one gap. [Text 1] > Insert both alternative pitch rows under the same ruler and bracket each listed gap. [Text 2] > Hold the common horizontal scale and align the three gap labels for comparison. [Text 3]
Data: E7
Why here: New. The table shows that an interval is a concrete part of a recording specification for each quantity.
Talk: Read the rule in seconds rather than as a count. | It gives the values without explaining their selection. | A faster change generally calls for a closer look in time.

## 18. `footsteps` topic 1, analogy, 1.5 min (ends at 29)
**A gap is visible between each pair of steps.**
Remember: The sampling interval is the time from one reading to the next.
Screen: A footprint trail crosses three paving slabs. A timer token lands with each footstep.
Steps: Stamp the first two footprints and stretch a small clock ribbon from one stamp to the next. > Stamp a third footprint late and grow its ribbon while leaving the first one unchanged. [Remember]
Data: illustration
Why here: New. Footsteps are reading events and the timer ribbons are elapsed times from each event to the next.
Talk: The ribbon measures waiting time. | A real walker can take the same time over different distances. | The drawing uses distance only to show the timing.

## 19. `sample-gap` topic 1, definition, 2 min (ends at 31)
**The sampling interval is the gap between readings.**
Text: Tₛ is the gap for equally spaced readings. / tₙ = n × Tₛ. With Tₛ = 1 ms, reading n = 3 lands at tₙ = 3 ms.
Labels: Elapsed time (ms) / Reading index n
Remember: Count gaps from the first reading, whose index is zero.
Screen: A 0–4 ms strip holds a blue dot on each integer tick and numbered index cards above the dots.
Steps: Stretch a bracket between the first two dots and transfer the 1 ms gap to the Tₛ label. [Text 1] > Move three unit brackets together from the origin, insert 3 and 1 ms into the equation and land the tₙ tag on dot 3. [Text 2] [Remember]
Data: Teaching clock with 1 ms gaps
Why here: From deck slide 10 and 30. The index sits above a physical time so that students can translate a row number into a moment under the equal-gap assumption.
Talk: The moment of the first reading defines elapsed time zero here. | Integer n counts completed gaps. | A device can record clock times with the values too.

## 20. `stamp-why` topic 1, why, 1.5 min (ends at 32.5)
**Why learn time stamps? Blackout investigators had to cross-check clocks.**
Text: After the 2003 US–Canada blackout, some computer event times were inaccurate. / Backlogs or clocks out of step complicated the event order. / Investigators cross-checked records.
Labels: Schematic
Screen: Two event-log stacks sit above an empty timeline with clock and queue symbols.
Steps: Fan out the two logs and flag their time columns without inventing event names or time offsets. [Text 1] > Slide the queue and clock symbols next to the flags to show the two reported sources of error. [Text 2] > Lay a comparison ruler between the logs while leaving disputed times unfilled. [Text 3]
Data: E8
Why here: New. The issue was how to order the evidence after the event, so timestamps themselves require scrutiny.
Talk: The clock issue belongs to the investigation. | A time in a file can reflect the clock or the queue. | Ask which event the clock tag describes.

## 21. `mail-stamp` topic 1, analogy, 1 min (ends at 33.5)
**A stamp keeps a letter tied to a time.**
Remember: A time stamp can travel with its reading when the file is moved.
Screen: Two envelopes arrive at a sorting desk with loose clock slips nearby and a stamp fixed above the desk.
Steps: Push the two envelopes into the desk one at a time and stamp a clock face on each corner. > Swap their arrival order at a second desk and circle the stamps still on their own envelopes. [Remember]
Data: illustration
Why here: New. The envelopes are readings, their stamps are recorded times, and the two desks are measurement and receipt.
Talk: A postmark tells us when the letter got stamped. | It can differ from the writing time. | A device's clock tag needs the same interpretation.

## 22. `time-stamp` topic 1, definition, 1.5 min (ends at 35)
**A time stamp records when an event occurred.**
Text: This value of 4 V was measured at 09:00:02. / The next clock tag, 09:00:05, is 3 s later.
Labels: Clock time / Reading
Remember: Subtract comparable time stamps to find an elapsed gap.
Screen: Two voltage cards sit beside an empty clock column and a separate span ruler.
Steps: Attach the first time tag to its voltage card and carry both into the same table row. [Text 1] > Attach the second time tag, then carry both times onto the ruler and fill the 3 s bracket. [Text 2] [Remember]
Data: Teaching times and voltage
Why here: New. Building the row shows which value the clock describes and gives students a practical subtraction test.
Talk: Check both stamps use the same clock basis. | Time recorded by the sensor can differ from time received. | Apply that check before comparing gaps.

## 23. `uneven-why` topic 1, why, 1.5 min (ends at 36.5)
**Why learn uneven sampling? Observation times could mimic a planet.**
Text: An Alpha Centauri B candidate repeated every 3.24 days. / A simulation without a planet repeated the detection at the same observing times. / The signal almost certainly came from those times.
Labels: Schematic / Candidate / Simulation
Screen: A star sits above two aligned report strips with shared uneven time marks shown schematically, without a plotted observation series.
Steps: Place the 3.24-day candidate tag beside the star and illuminate its report strip. [Text 1] > Copy the observing-time guides to the simulation strip and place the same detection tag beside it. [Text 2] > Keep both tags visible while framing the matching timing marks as the authors' explanation. [Text 3]
Data: E9
Why here: New. An identical set of observation times can matter even when the physical explanation changes.
Talk: The abstract supports the qualified conclusion. | The second strip is a simulation. | The timing pattern is the shared feature.

## 24. `two-paths` topic 1, analogy, 1 min (ends at 37.5)
**Some walkers leave gaps of different lengths.**
Remember: Look at individual gaps before treating the times as equally spaced.
Screen: Two footprint trails cross a tiled floor, one on successive tiles and one skipping a tile.
Steps: Stamp the upper sequence at regular positions, then stamp the lower sequence with a missing middle position. > Carry ribbons of the actual gap lengths from each trail to matching rows below. [Remember]
Data: illustration
Why here: New. Tile positions represent times, footprints represent readings, and the ribbons show equal or unequal waits.
Talk: Foot placement stands for the clock in the drawing. | Actual timing can vary by small fractions of a gap. | The comparison still uses consecutive times.

## 25. `equal-times` topic 1, definition, 1.5 min (ends at 39)
**Uniform sampling gives equal gaps between readings.**
Text: Times 0, 1 and 2 s give gaps of 1 and 1 s.
Labels: Time (s)
Remember: A single gap describes the schedule when all gaps match.
Screen: Place three numbered blue circles on a 0–3 s ruler at 0, 1 and 2.
Steps: Slide a one-second bracket along the first two gaps and snap a copy above each one. [Text 1] > Stack the two bracket copies under the axis to show their ends land together. [Remember]
Data: Teaching times
Why here: New. The sliding bracket defines uniformity as a property of the gaps that students can test from timestamps.
Talk: Equal gaps do not imply equal values. | The test works with fractions of a second. | Check the corresponding unequal case.

## 26. `unequal-times` topic 1, definition, 1.5 min (ends at 40.5)
**Non-uniform sampling gives unequal gaps between readings.**
Text: Times 0, 1 and 3 s give gaps of 1 and 2 s.
Labels: Time (s)
Remember: Keep individual time stamps when the gaps vary.
Screen: Three amber diamonds sit on a 0–3 s ruler opposite three slots in a clock table.
Steps: Drop the three numbered time tags onto their matching clock positions and draw the unequal brackets. [Text 1] > Move the brackets to a common left edge, keeping the longer one visibly extended past one second. [Remember]
Data: Teaching times
Why here: New. A familiar set of times makes visible which missing instant breaks the equal spacing.
Talk: Calling them first, second and third still works. | Later calculations can require equal gaps. | Retaining clock times lets us check that assumption.

## 27. `leads-why` topic 1, why, 1.5 min (ends at 42)
**Why learn about channels? More ECG leads helped detect heart attacks.**
Text: One Greek hospital studied 186 patients. / Twelve leads identified the severe heart attack type in 158. Three extra back leads were needed in the other 28.
Labels: Schematic / 158 patients / 28 patients
Screen: A clinical lead sketch stands beside one 186-patient bar divided by the reported counts.
Steps: Extend the outline of the full study bar to 186 and centre the hospital label above it. [Text 1] > Fill the 158 portion, then light the rear-lead icons beside the remaining 28. [Text 2]
Data: E10
Why here: New. The extra measurements had diagnostic value in this study because they described the heart from other locations.
Talk: Lead signals are separate channels in our vocabulary. | This study compares twelve with fifteen leads. | Each lead can add a different view at the same time.

## 28. `stage-mics` topic 1, analogy, 1 min (ends at 43)
**Two microphones hear different parts of one stage.**
Remember: Keep simultaneous readings separate when their sources matter.
Screen: A drum and a singer stand on a stage with one microphone close to each and two labelled wires.
Steps: Send an illustrated drum pulse chiefly down the drum wire and freeze its colour and stripe at the recorder. > Send a voice cue chiefly down the other wire and stack the two slips at one clock mark. [Remember]
Data: illustration
Why here: New. Each microphone and wire stand for an input, and the paired slips show readings from one moment.
Talk: Each microphone can hear some of both sources. | Separate cables preserve two perspectives. | The clock lets us compare those views.

## 29. `channel` topic 1, definition, 1.5 min (ends at 44.5)
**A channel is one stream of readings from an input.**
Text: One voltage probe gives a single-channel record. / Two inputs give two columns in a multichannel record.
Labels: Time / Probe A / Probe B
Remember: A common time column lets you compare simultaneous readings.
Screen: An empty table has a time spine and a removable second voltage column.
Steps: Drop probe A's 2 V value into the first slot at 1 s and trace its wire upward. [Text 1] > Unfold probe B's column and drop its 5 V value on the same row while keeping the streams distinct. [Text 2] [Remember]
Data: Teaching values at 1 s
Why here: New. A second column establishes the independent input without confusing the number of rows with the number of streams.
Talk: A channel may have a different unit from its neighbour. | Two columns need a shared time basis for direct row comparisons. | Input and time can both be recorded explicitly.

## 30. `glucose-now-why` topic 1, why, 2 min (ends at 46.5)
**Why learn when data arrive? Glucose alarms were available during activity.**
Text: Over four active days in the CORRIDA trial, adults spent 6.8% versus 11.4% of time with low sugar. / The first device showed values with alarms. The other showed them later, when scanned.
Labels: Schematic / 60 adults
Screen: Two percentage bars share a 0–12% scale with an alarm icon and a scan icon parked at the sides.
Steps: Extend the bars to 6.8% and 11.4% on the same ruler, then frame the active days. [Text 1] > Move the alarm and scan icons to their corresponding bars without animating a change in anyone's glucose. [Text 2]
Data: E11
Why here: New. Delivery time changes the opportunities for a person to see and act on a reading.
Talk: The trial compared two devices with different features. | The comparison includes alarms. | The scan device illustrates later access, with the archive distinction developed next.

## 31. `live-match` topic 1, analogy, 1 min (ends at 47.5)
**A match can be followed live or replayed later.**
Remember: The same event can support an immediate decision or a later review.
Screen: A pitch drawing feeds two display cards, a live scoreboard and an archive replay with a clock badge.
Steps: Move one score event straight onto the scoreboard and file a copy in a closed folder. > Advance the wall clock, then open the folder and show the same event with its original time badge. [Remember]
Data: illustration
Why here: New. The score event is the reading, the scoreboard is immediate use and the replay is later use of a saved record.
Talk: Even a live broadcast has some delay. | Useful speed depends on the decision to make. | A record needs its original times in both uses.

## 32. `real-time` topic 1, definition, 1.5 min (ends at 49)
**Real-time data arrive in time to act.**
Text: A reading made at 12:00:01 arrives at 12:00:02. / The one-second delay fits this task.
Labels: Made / Received
Remember: A useful delay depends on how soon the task needs a decision.
Screen: A sensor arrow goes to a display under two clock badges and a teaching deadline at 12:00:03.
Steps: Put the first badge on the moving reading and attach the second badge when it reaches the display. [Text 1] > Sweep a brace across one second and stop it before the deadline marker. [Text 2] [Remember]
Data: Teaching clocks and task deadline
Why here: New. One elapsed second becomes meaningful only against a task deadline, which makes the idea practical.
Talk: Immediate use can tolerate a short delay. | Name the task and deadline before choosing equipment. | The same record can also be stored.

## 33. `historical-data` topic 1, definition, 1.5 min (ends at 50.5)
**Historical data are stored readings used later.**
Text: A reading made at noon can be opened at 4 pm. / Its measurement time remains noon.
Labels: Recorded / Read later
Remember: Keep measurement time separate from the time a file is opened.
Screen: A folder sits between a noon recorder badge and a review screen with a 4 pm badge.
Steps: Slide a tagged reading into the folder at noon, then move the wall clock to 4 pm. [Text 1] > Reopen the folder and match the noon tag to the original recorder badge. [Text 2] [Remember]
Data: Teaching clock times
Why here: New. The original tag survives the delay, which distinguishes event time from the process of reading an archive.
Talk: Reading later still lets us compare earlier events. | A factory alert may need the value earlier. | This distinction applies regardless of the number of inputs.

## 34. `record-goal` topic 1, goal, 1.5 min (ends at 52)
**Keep the information that makes each reading useful.**
Text: Record the value, unit, measurement time and input.
Labels: Time / Input / Value / Unit
Remember: A value can be compared once we know what it measures and when.
Screen: Four tags surround a single record card beside two voltage probes.
Steps: Release a bare value tile from the recorder and pause before it reaches the empty card. > Attach the correct probe, volts and clock tags and place the completed row in the file. [Text 1] [Remember]
Data: Teaching record format
Why here: New. The goal makes a usable row the common result of the time, units and input examples.
Talk: Read the bare value first. | Add each tag and ask what decision it enables. | Then inspect what the filled row still cannot tell us.

## 35. `record-limits` topic 1, limits, 1.5 min (ends at 53.5)
**A plotted line can hide missing knowledge.**
Text: Only the dots were read from the probe. The path between them is an estimate.
Labels: Time (s) / Voltage (V)
Remember: A smooth drawing can hide a change between measured moments.
Screen: Two blue dots at 0 and 2 s sit on a 0–3 V plot beside removable dashed curve overlays.
Steps: Plant the two solid dots first and draw two alternative dashed paths between them without moving the dots. [Text 1] > Toggle between the two paths while keeping the measured dots fully dark and their positions fixed. [Remember]
Data: Teaching dot pair
Why here: From deck slide 29. Two visible paths that meet the same dots show what a line added to a time record can assume.
Talk: Both paths match the stored points. | The recorder never observed the dashed portions. | Next we see how a real measurement becomes one of those points.

## 36. `adc-outline` topic 2, outline, 1 min (ends at 54.5)
**Turn readings into codes**
Text: The clock chooses when. The converter chooses which voltage level and which code to store.
Screen: Open the staircase card and show a column of clock dots beside the numbered steps.
Steps: Bring the clock row and step drawing into the second outline card and retain the covered first card at full strength.
Data: illustration
Why here: New. Two independent choices explain why a smooth signal becomes a row of codes.
Talk: Attend to the horizontal clock marks. | Then attend to the vertical steps. | Both decisions survive in the file.

## 37. `sensor-why` topic 2, why, 1.5 min (ends at 56)
**Why learn sensor acquisition? Genesis switches missed the braking.**
Text: In 2004 the capsule's switches were designed the wrong way round. / They failed to detect braking. The parachutes never started, and the capsule hit the ground.
Labels: Schematic
Screen: Draw a capsule cross-section with a switch and an arrow showing the direction of braking on descent.
Steps: Bring the braking arrow beside the installed switch and shade the reported design orientation. [Text 1] > Trace the interrupted switch-to-parachute path and stop at the written finding on the ground outline. [Text 2]
Data: E12
Why here: New. A signal chain has nothing useful to convert if the first component responds to the wrong physical direction.
Talk: Genesis used switches rather than analogue transducers. | The switches were meant to respond to braking on descent. | For a continuous measurement, the direction and mounting still matter.

## 38. `interpreter` topic 2, analogy, 1 min (ends at 57)
**An interpreter carries meaning into another form.**
Remember: A sensor translates a physical quantity into a signal the recorder can receive.
Screen: An interpreter stands between a speaker and a listener, with a message card on each side.
Steps: Move a patterned card from the speaker to the interpreter and turn it into a written slip. > Deliver the slip to the listener and align the matching pieces of meaning on both cards. [Remember]
Data: illustration
Why here: New. The speaker is the measured object, the interpreter is the sensor and the slip is its output signal.
Talk: The listener can work with the written slip. | Human interpretation may change the meaning. | A calibrated device supplies a specified physical relation.

## 39. `sensor` topic 2, definition, 1.5 min (ends at 58.5)
**A sensor turns a physical change into a usable signal.**
Text: A transducer can turn acceleration into voltage. / At 2 V per m/s², 1 m/s² gives 2 V.
Labels: Acceleration / Voltage
Remember: A known calibration links a voltage back to the physical quantity.
Screen: A motor probe has an input dial from 0–2 m/s² and an output dial from 0–4 V.
Steps: Move the motor arrow into the probe and line up the acceleration and voltage dials. [Text 1] > Carry 1 and the calibration factor into a multiply line, then move the output needle to 2 V. [Text 2] [Remember]
Data: Teaching zero offset and sensitivity
Why here: New. A calibration example maps the physical unit to a voltage before the clock or codes enter.
Talk: A particular transducer has a rated measurement range. | Direction and mounting affect what it feels. | The voltage goes into the rest of the acquisition chain.

## 40. `acquisition` topic 2, method, 1.5 min (ends at 60)
**Four stages carry a measurement into a file.**
Text: Probe → analogue conditioning → converter → stored numbers.
Labels: Physical motion / Continuous voltage / Stored values
Remember: Each stage must suit the physical change you want to record.
Screen: Stack four connected blocks with a motor icon above and a file below, sharing one vertical path on mobile.
Steps: Carry the motion arrow to the probe and draw a continuous wire towards the next two blocks. > Move one conditioned voltage pulse into the converter and send a number tile into the file. [Text 1] [Remember]
Data: Illustration of a motor acquisition chain
Why here: From deck slide 8. The four stations show where each operation belongs before its individual lesson.
Talk: Conditioning may amplify the voltage and reduce unwanted fast motion. | We return to the protective filter in the next topic. | First decide when a reading is taken.

## 41. `sampling-why` topic 2, why, 1.5 min (ends at 61.5)
**Why learn sampling? The telephone standard specifies when to read speech.**
Text: G.711 recommends 8,000 values per second. / Each value uses eight binary digits.
Labels: Schematic / ITU G.711
Screen: A handset points to a one-second bracket and an eight-cell code strip. Leave intermediate timings unplotted.
Steps: Slide the standard's 8,000-per-second tag under the full second bracket and light the handset. [Text 1] > Draw a line from one value tile to the eight-cell strip and expose its eight positions. [Text 2]
Data: E13
Why here: New. The standard gives two separate choices in a familiar system, and the first controls which moments are read.
Talk: Eight thousand is the number of moments per second. | Eight digits describe each reading. | G.711 uses unequal voltage steps, unlike the ideal classroom converter.

## 42. `camera-flash` topic 2, analogy, 1 min (ends at 62.5)
**A flash catches the height of a moving toy.**
Remember: Sampling keeps the value at a selected moment.
Screen: A toy lift moves behind a shutter with a height scale, a camera and a row for snapshots.
Steps: Move the lift continuously while leaving the snapshot row blank between flashes on the camera. > Flash twice and slide one height slip from each frozen image into the row. [Remember]
Data: illustration
Why here: New. Toy height is voltage, each flash is a reading instant and its slip is the captured value.
Talk: The toy continues to move between flashes. | A real camera exposes for a short time. | Our first calculation treats capture as instantaneous.

## 43. `sample-hold` topic 2, definition, 2 min (ends at 64.5)
**Sampling keeps the signal value at selected moments.**
Text: Sample-and-hold captures a voltage and briefly holds it. / x(1 ms) = 4 V gives x[1] = 4 V.
Labels: Time (ms) / Voltage (V)
Remember: This step chooses when to read the voltage.
Screen: On a 0–3 ms, 0–8 V graph with a changing trace, draw a separate hold shelf below the trace.
Steps: Sweep a clock hand to 1 ms, pause a 4 V dot on the trace and copy its height to the shelf. [Text 1] > Move the copied dot to slot 1 and carry its time, value and index into the notation. [Text 2] [Remember]
Data: Teaching trace through 4 V at 1 ms
Why here: New. Separate continuous and indexed notation gives a readable meaning to a captured voltage before rounding it.
Talk: The clock gives the index and instant. | The hold gives the later conversion circuit time to work. | The trace continues behind the selected dot.

## 44. `motor-snapshot` topic 2, signal, 1.5 min (ends at 66)
**The same motor motion continues between readings.**
Text: Each tick selects one point on the voltage trace.
Labels: Time (ms) / Voltage (V)
Remember: Many points can describe the motion, while every stored point belongs to one moment.
Screen: Use paired 0–20 ms and 0–8 V axes. Upper: complete voltage x(t)=4+2 cos(2π·100t). Lower: only measured blue dots at each 2 ms tick.
Steps: Scan guides upward from three consecutive clock marks until they touch the blue hum trace. [Text 1] > Deposit the measured dots on the aligned lower axes, then sweep a vertical cursor across both views so the absent lower detail is clear. [Remember]
Data: Simulated, offset and scaled 100 Hz motor component
Why here: New. The voltages show how a clock turns a continuous sensor output into separate events without yet choosing levels.
Talk: The voltage offset keeps the demonstration within the ideal converter's range. | The record keeps the heights at the ticks. | Next we see how those heights become allowed levels.

## 45. `weather-rounding` topic 2, why, 1.5 min (ends at 67.5)
**Why learn quantisation? Weather stations round temperature to whole degrees.**
Text: US automatic stations round the five-minute average to the nearest whole °F. / They then convert and round to the nearest 0.1 °C.
Labels: Schematic / Station procedure
Screen: Three unnumbered temperature-processing boxes stand under a five-minute clock, with °F and °C tick icons.
Steps: Run the clock through its five-minute bracket and step the °F ruler to its whole-number tick spacing. [Text 1] > Carry that rounded slot through the conversion arrow and reveal the finer °C ticks beside the last box. [Text 2]
Data: E14
Why here: New. A documented rule shows that rounding can happen in a device's processing after voltage conversion too.
Talk: Here the station rounds a computed temperature. | The °C unit conversion is a second step. | Our classroom voltage levels use the same idea of allowed values.

## 46. `staircase` topic 2, analogy, 1.5 min (ends at 69)
**A staircase offers fixed heights beside a ramp.**
Remember: Quantisation assigns each reading to an allowed level.
Screen: A continuous ramp rises beside a staircase of equal steps with dashed horizontal guides at each tread.
Steps: Move a puck steadily up the ramp and draw a horizontal guide towards the nearest stair tread. > Snap a copied puck to the tread, then repeat just beyond a midpoint to show the next jump. [Remember]
Data: illustration
Why here: New. Ramp heights are input voltages, treads are allowed levels and snapping is the decision rule.
Talk: The ramp carries all intermediate heights. | A real converter has a finite top and bottom. | The next slide shows those limits explicitly.

## 47. `quantisation` topic 2, definition, 2 min (ends at 71)
**Quantisation assigns a reading to an allowed level.**
Text: The ideal 0–8 V converter offers levels 0 to 7 V. / To the nearest level: 3.2 V becomes 3 V.
Labels: Input (V) / Level (V)
Remember: Nearby input values can share the same stored level.
Screen: An input ruler spans 0–8 V, an output ruler carries levels 0 through 7 V, and 3.2 is the input marker.
Steps: Lay down the eight level ticks and project the 3.2 V pointer horizontally towards the output ruler. [Text 1] > Compare the distances to levels 3 and 4 and snap the output marker to 3 V. [Text 2] [Remember]
Data: Teaching ideal converter, nearest with ties rounded up and saturation
Why here: New. The distance comparison introduces rounding as a visible choice and supplies a voltage level for the code example.
Talk: With these conventions the allowed voltages end at 7 V. | A value just above 7 V can still round to 7 V. | From 7.5 V the requested higher code saturates at 7 V.

## 48. `encoding-why` topic 2, why, 2 min (ends at 73)
**Why learn digital encoding? Ariane's guidance conversion failed.**
Text: A 64-bit number was too large for a signed 16-bit integer. / Both reference systems lost guidance. Ariane 501 broke up about 37 seconds after ignition.
Labels: Schematic / Guidance software
Screen: A source number box and narrower destination box lead to two guidance system blocks on a report timeline.
Steps: Move the source box towards the integer receiver, stop at its boundary and mark the failed conversion. [Text 1] > Flag both guidance branches and advance the timeline to the reported breakup, leaving only a text marker. [Text 2]
Data: E15
Why here: New. The inquiry illustrates a limit of code formats without conflating the guidance computer with an ADC.
Talk: A signed 16-bit integer can store numbers up to 32,767. | The conversion was in software and failed in both systems. | Our ideal converter assigns codes within a deliberately chosen range.

## 49. `pigeonholes` topic 2, analogy, 1 min (ends at 74)
**A rack gives every compartment its own address.**
Remember: Digital encoding gives each allowed level its own code.
Screen: A numbered rack faces four envelopes and a label maker that starts blank.
Steps: Place two envelopes into separate compartments and turn the drawer tags towards the viewer. > Carry the selected compartment's tag to the outgoing receipt and keep the original drawer in place. [Remember]
Data: illustration
Why here: New. Compartments stand for voltage levels, their addresses for codes and a receipt for the saved bit pattern.
Talk: Two letters in one compartment share its address. | Actual codes have a fixed length in this example. | The next slide reads one from its digits.

## 50. `encoding` topic 2, definition, 2 min (ends at 76)
**Digital encoding gives each level a binary code.**
Text: Three positions have weights 4, 2 and 1. / 3 = 0×4 + 1×2 + 1×1, so level 3 becomes 011.
Labels: Level number / Binary code
Remember: The code identifies the selected level after rounding.
Screen: An eight-row rack pairs 0 through 7 with 000 through 111 and has weight cards above the digits.
Steps: Align the 4, 2 and 1 weight cards with three empty digit slots to build the code format. [Text 1] > Move the level-3 tag to the table, show the two contributing weights and stamp 011 into its row. [Text 2] [Remember]
Data: Teaching straight binary code
Why here: New. The weighted positions show how the number in the file can be decoded back to one level.
Talk: The leading zero keeps this code three positions long. | The stored pattern says level 3 rather than the original 3.2 V. | Enough positions are needed for every allowed level.

## 51. `seismic-why` topic 2, why, 1.5 min (ends at 77.5)
**Why learn bit depth? Seismometers must record small and large shaking.**
Text: USGS describes 24-bit digitisers with high-gain and low-gain sensors. / Both gains help keep different sizes of motion on scale.
Labels: Schematic / High gain / Low gain
Screen: Two USGS equipment paths sit beside small and large shaking icons and a shared 24-bit badge.
Steps: Join both gain paths to the digitiser badge without drawing an earthquake trace or inventing amplitude bounds. [Text 1] > Route the small and large motion icons to the intended gain paths and retain both labels. [Text 2]
Data: E16
Why here: New. The equipment choice shows that a large code space is only part of a useful measuring range.
Talk: Gain describes how much the sensor or circuit scales the input. | A stronger input scaling helps small motions stand out. | A lower gain can keep stronger motions from running off scale.

## 52. `two-rulers` topic 2, analogy, 1 min (ends at 78.5)
**Two rulers divide the same length differently.**
Remember: More divisions can distinguish smaller differences over the same span.
Screen: One coarse ruler and one fine ruler span a block of equal length with two close pencil marks.
Steps: Lay both rulers against the block with their left and right ends aligned. > Move two pencils towards the marks, showing distinct fine ticks where the coarse ruler shares a tick. [Remember]
Data: illustration
Why here: New. Ruler span is the voltage range, ticks are levels and fineness is the spacing between levels.
Talk: The same ruler length can have many more marks. | Fine marks can still start at the wrong zero. | More divisions do not guarantee the device reads true.

## 53. `bit-depth` topic 2, definition, 1.5 min (ends at 80)
**Bit depth counts digits in one sample code.**
Text: b is bit depth. L is the number of levels. / L = 2ᵇ. Three bits give 2³ = 8 levels.
Labels: Bits b / Levels L
Remember: Each added bit doubles the number of possible codes.
Screen: Grow a two-branch tree from one empty position to three digit positions and eight leaves.
Steps: Open the digit slots in order and split every current branch into a 0 branch and a 1 branch. [Text 1] > Count the eight leaves, group the three doublings into the power and return 8 to the rack. [Text 2] [Remember]
Data: Teaching three-bit codes
Why here: New. Doubling the tree connects the number of code positions to the number of distinguishable levels.
Talk: The eighth code is 111 because counting starts at zero. | A fourth bit would make sixteen codes. | The same voltage span would then have smaller steps.

## 54. `adc-definition` topic 2, definition, 1.5 min (ends at 81.5)
**An ADC turns analogue voltage into digital codes.**
Text: An analogue-to-digital converter reads, rounds and encodes. / At 1 ms: 3.2 V → 3 V → 011.
Labels: Capture / Round / Encode
Remember: The timing and voltage steps describe different choices in the conversion.
Screen: Three connected stations show the clock guide, the voltage stair and the code table from the previous examples.
Steps: Press the clock onto the first station and follow its reading as it passes through the rounding block. [Text 1] > Move the 3.2 V tag down to 3 V and stamp 011 into the slot labelled 1 ms. [Text 2] [Remember]
Data: Teaching ideal converter and voltage
Why here: New. The assembled chain ties the three conversion actions to the examples of a held input, a chosen level and a code.
Talk: This example uses one captured instant. | The voltage is already held before the rounding decision. | Next use the allowed code count to compute each voltage step.

## 55. `adc-resolution` topic 2, definition, 2 min (ends at 83.5)
**ADC resolution gives the voltage step size.**
Text: Step = voltage range ÷ 2ᵇ, where b is bit depth. / 8 V ÷ 2³ = 1 V per step.
Labels: Range / Adjacent levels
Remember: More bits make smaller steps for a fixed voltage range.
Screen: Bracket 0–8 V on the common ruler and align eight one-volt cells with levels at their lower ends.
Steps: Carry the 8 V span into the numerator and the code tree's eight leaves into the denominator. [Text 1] > Slide the quotient back onto the adjacent 3 V and 4 V ticks and span them with a 1 V brace. [Text 2] [Remember]
Data: Teaching ideal 0–8 V converter
Why here: New. The cell picture distinguishes the nominal 8 V range from the last allowed level at 7 V.
Talk: Resolution measures how small a change can separate adjacent levels. | Real accuracy needs a reference check as well. | A different range changes the voltage step for the same number of bits.

## 56. `rounding-why` topic 2, why, 1.5 min (ends at 85)
**Why learn quantisation error? Double rounding changed temperature records.**
Text: A study found rounding bias in 63% of 644 million daily temperatures. / The average size of the correction was 0.018 °C.
Labels: Schematic / Temperature records
Screen: An archive icon feeds two rounding blocks, then a percent bar and a separate °C result tile.
Steps: Carry the archive size to the full bar and fill its 63% segment while keeping both rounding blocks visible. [Text 1] > Place the 0.018 °C result on its own scale card beside the proportion, preserving their different units. [Text 2]
Data: E17
Why here: New. A frequent rounding effect can have a small reported size, and students need both facts to interpret it.
Talk: This was rounding of stored records, outside a converter. | The authors considered global average trends unlikely to be affected. | We can calculate one difference exactly in the ideal converter.

## 57. `shoe-fit` topic 2, analogy, 1 min (ends at 86)
**The nearest shoe size still leaves a gap.**
Remember: The rounding error is the difference left after selecting a level.
Screen: A foot outline lies between two equally spaced sole outlines on a horizontal sizing rack.
Steps: Move the foot outline along the sizing rack to a position just above the smaller outline. > Select the closer sole and draw a short arrow from the foot mark back to its size. [Remember]
Data: illustration
Why here: New. The foot is the input, the stocked sizes are levels and the arrow is the signed remainder after selection.
Talk: A comfortable shoe often needs extra room. | The voltage rule here uses numerical closeness. | Only a shoe within the stocked span can follow that rule well.

## 58. `quantisation-error` topic 2, definition, 2 min (ends at 88)
**Quantisation error is level minus input voltage.**
Text: 3.2 V becomes 3 V, so error = 3 − 3.2 = −0.2 V. / Nearest rounding without clipping gives at most half a step.
Labels: Input / Selected level
Remember: Above the upper rounding threshold, clipping can exceed half a step.
Screen: Expand the 3–4 V ruler with midpoint 3.5 V and an arrow from 3.2 V back to 3 V.
Steps: Place the original and rounded pins, then drag both tags into the subtraction line and return −0.2 V to the arrow. [Text 1] > Swing the input arrow to the midpoint and place a half-volt brace over the longest normal rounding distance. [Text 2] [Remember]
Data: Teaching 1 V steps, bound in unsaturated interval only
Why here: New. A signed arrow marks what was lost by rounding and prepares students to distinguish normal error from overload.
Talk: The half-step bound applies within the nominal range up to 7.5 V. Top-code saturation can exceed that bound. | The ideal converter saturates at its highest code 111 for requested codes from 7.5 V upward. | At 7.8 V its error is −0.8 V.

## 59. `converter-goal` topic 2, goal, 1.5 min (ends at 89.5)
**Choose a voltage range that can hold the motion.**
Text: Keep expected peaks inside the usable range and choose a step small enough for the changes of interest.
Labels: Input span / Allowed levels
Remember: Range and step must suit both the largest and smallest changes you need.
Screen: A motor reading window and two converter rulers of the same bit depth but different spans sit on one volts scale.
Steps: Lay the narrow ruler over the faint expected-voltage strip and flag the exposed peaks outside its endpoints. > Replace it with the wider ruler and draw the now larger gaps between its ticks. [Text 1] [Remember]
Data: Teaching range comparison
Why here: New. Selecting the range creates the exact compromise that the arithmetic of the previous slides predicts.
Talk: A bigger span can prevent overload. | With the same number of codes its steps become larger. | The signal's small changes also matter.

## 60. `converter-limits` topic 2, limits, 2 min (ends at 91.5)
**Clipped peaks share the same top code.**
Text: 7.8 V and 8.4 V both give 111 in this converter. / Their heights can no longer be distinguished.
Labels: Voltage (V) / Top code
Remember: Extra digits help only where the signal fits within the working range.
Screen: Two voltage markers on 0–9 V align above one output ruler with a hard cap at level 7.
Steps: Push the first high marker through rounding until the output stalls at 111, then do the same with the higher marker. [Text 1] > Stack their identical code tiles while leaving the original voltages at visibly different heights. [Text 2] [Remember]
Data: Teaching inputs above the 7.5 V threshold
Why here: New. Two physical voltages with identical codes demonstrate the loss caused by overload independently of timing.
Talk: Their errors are −0.8 V and −1.4 V under the taught convention. | Bits and input span must be chosen together. | A separate loss can come from the clock itself.

## 61. `rate-outline` topic 3, outline, 1 min (ends at 92.5)
**Choose how often to measure**
Text: Check the fastest motion of interest, use a clock above twice its frequency, and reduce unwanted fast motion before conversion.
Screen: Open the two-wave card. Place a clock comb beside the two traces with later cards at 40%.
Steps: Bring the clock comb forwards without committing to a rate and hold the two wave shapes beside it.
Data: illustration
Why here: New. This section moves from the choice of clock to the input protection it needs.
Talk: Hold the two waves in view. | One may be useful and the other unwanted. | The clock cannot choose which entered the sensor.

## 62. `motor-goal` topic 3, goal, 2 min (ends at 94.5)
**The probe feels more than the motion we want.**
Text: Keep motion from 0 to 400 Hz. / The motor hums at 100 Hz and the probe also feels a 1,800 Hz rattle.
Labels: Hum / Rattle / Combined / Stored dots
Remember: Choose what to keep before deciding how to record it.
Screen: Four strips cover 0–20 ms with matched relative amplitude axes. Hum with amplitude 0.62, rattle with amplitude 0.38, then their sum (at most 1) and its recorded dots.
Steps: Draw the slow blue hum and the 0–400 Hz target badge together above the upper strip. [Text 1] > Draw the smaller rapid amber rattle, then add the two traces point by point in the third strip. [Text 2] > Drop clock marks onto the sum and copy only their heights to the fourth strip. [Remember]
Slider: Rate 1,000–20,000 samples/s, start 1,000. Hum, Rattle, Combined, Stored dots, All, Overlay.
Data: Simulated motor, cosines at zero phase, amplitudes 0.62 and 0.38 as in the deck
Why here: From deck slide 4. The four views establish what the sensor feels and why the desired record needs a specific front end.
Talk: The 400 Hz edge describes the measurement aim. | The 1,800 Hz component is real but unwanted in this task. | Keep this example on hand for the filter.

## 63. `rate-why` topic 3, why, 1.5 min (ends at 96)
**Why learn sampling rate? Heartbeat results depended on it.**
Text: Researchers reduced ECGs from 1,000 readings per second. / Results agreed very well at 500 and 250. Some agreed at 100. At 50 the results were unacceptable.
Labels: Schematic / Heartbeat timing study
Screen: A study table has original 1,000 at the top and four blank result cells aligned with the lower rates.
Steps: Move the original recording badge down to the four tested rate rows and keep the source rate on top. [Text 1] > Fill the results from the abstract at 500, 250, 100 and 50 with distinct line patterns and labels. [Text 2]
Data: E18
Why here: New. Testing one task at different clocks shows that the choice can change what an analysis can support.
Talk: At 100 the authors found time-based results adequate, but not all kinds of results. | The result concerns their variability measures. | Define how to count a recorder's clock.

## 64. `clock-clicks` topic 3, analogy, 1 min (ends at 97)
**More clicks fit in a second with shorter waits.**
Remember: For a regular clock, readings per second and seconds per reading are reciprocals.
Screen: Two mechanical clickers face a clock moving through one marked second and a rack for their tickets.
Steps: Advance the wall clock through one second and deposit two tickets at equal intervals in the upper rack. > Replay that second with four evenly timed clicks below and lay the two ticket gaps beside each other. [Remember]
Data: illustration
Why here: New. A click is a reading instant, one ticket represents its record and the wait between clicks maps to the sampling interval.
Talk: The shown count uses a one-second window. | Use its left endpoint and exclude its right endpoint. | The same rule scales to smaller gaps.

## 65. `sample-rate` topic 3, definition, 2 min (ends at 99)
**Sampling rate counts readings per second.**
Text: fₛ is sampling rate and Tₛ is the gap. / Tₛ = 1/fₛ. At 1,000 readings/s, Tₛ = 0.001 s = 1 ms.
Labels: Gap Tₛ / Time (ms)
Remember: A faster clock leaves less time between readings.
Screen: Show adjacent strips at 500 and 1,000 readings/s over 0–4 ms with tick marks and a blank reciprocal line.
Steps: Carry a one-second badge above the two tick rows and label the faster row with fₛ. [Text 1] > Transfer 1,000 into the denominator and return the computed 1 ms gap to neighbouring ticks. [Text 2] [Remember]
Data: Teaching clock strips
Why here: From deck slide 10 and 30. Connecting the reciprocal to a real tick gap prepares students to change the clock in the simulation.
Talk: Use readings per second to distinguish the clock from physical cycles per second. | Both can be expressed in Hz with context. | At 2,000 readings per second the same calculation gives 0.5 ms.

## 66. `rate-slider` topic 3, signal, 2 min (ends at 101)
**A faster clock places more dots on the same motion.**
Text: The blue motion repeats 180 times each second. / The slider changes the recorder clock.
Labels: Time (ms) / Relative amplitude
Remember: Changing the clock changes the dots while the physical wave stays fixed.
Screen: Show the 180 Hz cosine on a 0–50 ms, ±1 plot with amber dots and semitransparent sample guides.
Steps: Draw the fixed blue cosine with its label while the recorder's first row of clock guides waits below. [Text 1] > Raise the 200-per-second dots, then drag towards 1,000 and show more guides fill the same interval. [Text 2] > Return to 200 while holding the blue trace unchanged and compare the two dot patterns. [Remember]
Slider: Sampling clock 150–1,000 readings/s, start 200.
Data: Simulated unit cosine at 180 Hz
Why here: From deck slide 2. Reuse the interactive scene as a rate experiment because it directly changes the clock while preserving the input.
Talk: The slider only controls the recording. | Avoid drawing a definitive curve through the sparse points yet. | We will return to the doubt after the birds.

## 67. `sample-count` topic 3, definition, 2 min (ends at 103)
**Sample count depends on rate and duration.**
Text: N = fₛ × D. N counts samples, fₛ is rate and D is duration. / 1,000 readings/s × 2 s = 2,000 readings.
Labels: Duration (s)
Remember: A longer record at the same rate adds readings with the same spacing.
Screen: Two one-second bins each contain a 1,000-reading tile and feed an empty product underneath.
Steps: Extend the time brace across both bins and carry the per-second tile and duration tag into the equation. [Text 1] > Combine the two 1,000 tiles into 2,000 and set the result over the file tray. [Text 2] [Remember]
Data: Teaching regular clock, left endpoint included and right excluded
Why here: From deck slide 11 and 30. Counting fixed-width batches distinguishes collecting for longer from taking closer-spaced readings.
Talk: Seconds cancel with per-second in the product. | At 1,000 readings per second for 3 s the count is 3,000. | These counts use a window without its final endpoint.

## 68. `nyquist-why` topic 3, why, 1.5 min (ends at 104.5)
**Why learn the Nyquist frequency? A speech mode has an upper edge.**
Text: G.711.1 at 8,000 values per second delivers sound up to 4,000 Hz. / At 16,000 values per second it reaches 7,000 Hz.
Labels: Schematic / Coder modes
Screen: Two horizontal frequency strips share a 0–8 kHz ruler with isolated coder rate cards above them.
Steps: Set the upper rate card to 8,000 and slide its reported sound limit to the 4 kHz tick. [Text 1] > Set the lower card to 16,000 and move its sound limit to 7 kHz, holding the common scale. [Text 2]
Data: E19
Why here: New. The two mode limits motivate comparing half the clock with an actual system specification.
Talk: Four thousand is half of eight thousand. | Seven thousand is less than half of sixteen thousand. | Real equipment can reserve room below its theoretical edge.

## 69. `flipbook` topic 3, analogy, 1.5 min (ends at 106)
**A full turn needs room for both halves.**
Remember: Half the clock speed marks the sampling edge.
Screen: A paper flipbook shows a wheel card with one striped spoke and positions at 0°, 180° and 360°.
Steps: Stack the starting wheel card, then raise the opposite-facing card above it and mark one half-turn. > Return the spoke to its original position on the following card and mark the two card gaps across one turn. [Remember]
Data: illustration
Why here: New. The pages represent readings, the spoke a recurring state and each half turn the gap at the boundary.
Talk: Two gaps per turn describe the edge. | Whether the pages reveal the motion depends on what phase they catch. | The next equality example shows the trap.

## 70. `nyquist` topic 3, definition, 2 min (ends at 108)
**Nyquist frequency equals half the recorder clock.**
Text: fₙ = fₛ/2. fₙ is the Nyquist frequency and fₛ is the sampling rate. / 1,000 readings/s gives fₙ = 500 Hz.
Labels: Frequency (Hz)
Remember: Keep the desired band below the half-clock boundary.
Screen: Lay out a 0–1,000 frequency ruler with a hinged halfway pointer and a separate clock badge.
Steps: Slide the clock badge over the ruler and fold its length in half to mark the boundary with fₙ. [Text 1] > Move 1,000 into the equation, then settle the calculated 500 Hz tag at the midpoint. [Text 2] [Remember]
Data: Teaching clock and frequency ruler
Why here: From deck slide 13 and 30. The midpoint gives a calculable boundary without claiming useful operation right on it.
Talk: At 44.1 thousand readings per second the limit is 22.05 kHz. | Equipment specifications can give a smaller usable band. | Next test what happens at equality.

## 71. `theorem-why` topic 3, why, 1.5 min (ends at 109.5)
**Why learn the sampling theorem? It gives conditions for recovery.**
Text: Shannon's theorem uses a signal limited in frequency. / With limit W, its values at intervals of 1/(2W) seconds determine the signal under the theorem's conditions.
Labels: Schematic / Spacing 1/(2W) s
Screen: A theorem card has a frequency-edge ruler above it and an ideal row of unfilled, equally spaced markers below.
Steps: Draw the W marker across the ruler and shade only the region on its lower side. [Text 1] > Extend a brace between neighbouring marks and move the theorem's spacing expression onto it. [Text 2]
Data: E20
Why here: New. The original theorem gives a reason to know both the signal's frequency limit and the clock's gap.
Talk: W is the edge in Shannon's notation. | Shannon's spacing uses a limit W without a component at that edge. We teach the strict condition fₛ > 2B for the band we want. | An edge tone and a real filter both deserve care.

## 72. `swing-flash` topic 3, analogy, 1.5 min (ends at 111)
**Flashes can catch a swing only at its centre.**
Remember: Exactly two readings per cycle can miss a repeating movement.
Screen: Draw a child's empty swing as a pendulum, with a flash lamp facing the centre position.
Steps: Set the swing moving symmetrically, then flash only at its centre crossings and retain their matching snapshots. > Illuminate continuously in slow motion and trace the full excursion on both sides while the old snapshots remain. [Remember]
Data: illustration
Why here: From deck slide 14. The swing position is amplitude, one round trip is a cycle and the flash is the measurement clock.
Talk: The two centre crossings happen in opposite directions. | A still flash can hide the direction. | A sinusoid at this phase can give one row of zeros.

## 73. `band-rule` topic 3, definition, 2 min (ends at 113)
**The sampling theorem requires a frequency limit.**
Text: B is the highest signal frequency. Choose fₛ > 2B, where fₛ is the sampling rate. / For B = 400 Hz, choose above 800 readings/s.
Labels: Band edge B
Remember: The ideal recovery claim requires a band-limited signal and regular samples.
Screen: A band ruler runs from 0 to 400 Hz above a clock ruler marked 0–1,000 readings/s.
Steps: Draw the 400 Hz edge and carry B down to a doubled bracket on the clock ruler. [Text 1] > Transfer 400 and 2 into the comparison, then move the chosen clock marker strictly beyond 800. [Text 2] [Remember]
Data: Teaching 400 Hz band edge
Why here: From deck slide 14 and 30. Two aligned scales separate the physical band from the clock required to represent it.
Talk: The theorem is an ideal recovery result given its conditions. | Real signals are rarely exactly band-limited. | Extra margin gives a physical filter room to work.

## 74. `equality` topic 3, signal, 2 min (ends at 115)
**At equality the clock can catch only zeros.**
Text: A 400 Hz sine read at 800 readings/s lands on zero crossings at phase 0°. / A different phase moves the sample heights.
Labels: Time (ms) / Relative amplitude
Remember: Use fₛ > 2B so an edge tone can survive an unknown phase.
Screen: On 0–10 ms and ±1 draw a 400 Hz sine with ticks 1.25 ms apart.
Steps: Plant yellow dots at the zero crossings for phase zero, holding the sine excursions fully visible. [Text 1] > Sweep phase to 90° and show the dots reach alternating extrema without moving the ticks. [Text 2] [Remember]
Slider: Phase 0–90°, start 0°.
Data: Simulated sine at 400 Hz and clock at 800 readings/s.
Why here: From deck slide 14 and 29. The zero-crossing counterexample establishes why the strict design inequality matters.
Talk: At sample n the phase is πn plus starting phase. | For phase zero, the sine is zero at every recorded time. | At 90°, the samples alternate at the two extremes, illustrating why the sampled amplitude depends on phase at equality.

## 75. `under-why` topic 3, why, 1.5 min (ends at 116.5)
**Why learn undersampling? A fall detector lost performance with fewer readings.**
Text: Tests on public motion data showed a drop below about 10–15 values per second. / The authors found 20 can be enough for their detector.
Labels: Schematic / Tested detector
Screen: A 0–25 readings/s ruler has a bracket lane for the reported drop region and a separate marker at 20.
Steps: Move a test marker from 20 toward the 10–15 range and attach the observed performance warning there. [Text 1] > Return a separate recommendation token to 20 and keep the original test-region bracket visible. [Text 2]
Data: E21
Why here: New. The tests show a useful boundary depends on the task and data rather than on a single mandatory rate.
Talk: The study used existing public records. | Its authors tried a neural network. | A drawing of fast voltage motion makes the underlying risk visible.

## 76. `slow-glances` topic 3, analogy, 1 min (ends at 117.5)
**A few glances miss a runner's in-between moves.**
Remember: When readings are too far apart, fast changes can escape the record.
Screen: A runner moves between balance marks and a shutter reveals their position at marked clock events.
Steps: Lift the shutter briefly at two distant clock marks and pin a sketch of each captured pose below. > Pull back the foreground screen to reveal the turns that took place between the two poses. [Remember]
Data: illustration
Why here: New. Poses are readings, shutter openings are clock ticks and turns are changes missed by sparse timing.
Talk: Real runners can have very irregular motion. | That makes a general rate harder to choose. | Start by identifying what change matters for the task.

## 77. `undersampling` topic 3, definition, 1.5 min (ends at 119)
**Undersampling uses a clock too slow for the signal.**
Text: A desired 400 Hz component needs a clock above 800 readings/s. / At 600 readings/s, fₙ is only 300 Hz.
Labels: Desired edge / Clock boundary
Remember: Undersampling can change the apparent motion as well as miss detail.
Screen: Place a desired 400 Hz tag and a movable half-clock boundary on a 0–500 Hz ruler.
Steps: Place the desired band tag at 400 and double it into an 800 readings-per-second minimum marker. [Text 1] > Halve the teaching clock of 600 and slide the resulting 300 Hz boundary left of the desired tag. [Text 2] [Remember]
Data: Teaching rate and band
Why here: New. The comparison gives students a way to diagnose a clock's insufficiency before inspecting a suspicious trace.
Talk: Four hundred is part of the band we want. | Six hundred looks large until we compare its half. | Slow loggers illustrate a different practical purpose.

## 78. `solar` topic 3, signal, 2.5 min (ends at 121.5)
**A slow solar logger misses quick inverter ripple.**
Text: Cloud drift and ripple both change the voltage. / A minute-average record cannot establish the switching ripple.
Labels: Cloud drift / Inverter ripple / Bus voltage / Logger
Remember: Use a suitable faster measurement when the fast ripple is the question.
Screen: Four 0–1 screen-span strips show cloud drift, rapid ripple, weighted sum and sparse logger display with relative voltage on matching vertical rulers.
Steps: Run the blue slow drift and amber fast ripple separately; add copies into the third strip. [Text 1] > Place sparse logger markers below, distinguish them from minute averages in the caption, then overlay the traces and increase marker density. [Text 2] [Remember]
Slider: Display density 5–185 dots, start 5. Cloud, Ripple, Bus, Logger, All, Overlay.
Data: Simulated 0.62 drift plus 0.38 ripple, display density is illustrative
Why here: From deck slide 6 and 26. The paired time scales connect the clock limitation to a measurement goal that may differ from the logger's usual purpose.
Talk: Sparse dots illustrate timing, while a minute-average logger also averages over time. | Minute-average data support no switching-harmonic inference. | A separate high-rate measurement needs a safety-rated differential probe and isolated digitiser supplied by qualified staff.

## 79. `over-why` topic 3, why, 1.5 min (ends at 123)
**Why learn oversampling? More readings can improve resolution.**
Text: Analog Devices calculated 2,000 to 10,000 readings/s followed by filtering. / With suitable broadband random variation, the gain was about 1 bit.
Labels: Schematic / Manufacturer calculation
Screen: Two calculator cards show the input rate and an attached digital filter block, with a result cell beyond.
Steps: Slide the two rate tags into the manufacturer calculation and connect its higher-rate path to the filter block. [Text 1] > Move the variation condition above the filter and then open the result cell showing about one bit. [Text 2]
Data: E22
Why here: New. The calculation motivates the technique while keeping the required conditions next to the result.
Talk: The input in the calculation is a 1,000 Hz signal. | The result comes from a model calculation. | It assumes broadly spread random variation.

## 80. `coin-weights` topic 3, analogy, 1 min (ends at 124)
**Several nearby balance readings can steady an estimate.**
Remember: Extra readings may improve a combined estimate when small random differences vary between them.
Screen: One package sits on a scale with a pointer that jitters and a row of four result slips.
Steps: Hold the package still and catch four modest pointer differences on individual slips at consecutive looks. > Slide the slips towards a shared middle mark, retaining the original slips as light outlines. [Remember]
Data: illustration
Why here: New. Pointer looks represent close samples, small jitter represents input variation and the shared mark represents averaging.
Talk: A fixed offset would shift every slip together. | Real averaging can blur a changing quantity if the window is too wide. | Use the idea only where the signal is nearly steady across that window.

## 81. `oversampling` topic 3, definition, 2 min (ends at 126)
**Oversampling reads faster than the signal needs.**
Text: With suitable small random variation, averaging four times as many readings can give about one extra bit of resolution.
Labels: Close readings / Combined estimate
Remember: Extra readings alone leave the converter's step unchanged.
Screen: Over a short, nearly steady voltage segment show four closely spaced samples alternating around a level boundary.
Steps: Add three extra clock ticks inside the normal reading window and move their dots to the small simulated variations. > Gather the four values into a single averaging bracket and show an intermediate estimate between levels. [Text 1] [Remember]
Data: Teaching jitter crossing a voltage threshold, conceptual averaging
Why here: New. The shape shows why averaging can use differing codes, and why repeating an unchanged code cannot add voltage information.
Talk: About one bit per fourfold increase is a conditional rule. | If readings all land at the same code, this example gains nothing. | A delta-sigma input generally still needs simple analogue protection.

## 82. `alias-why` topic 3, why, 2 min (ends at 128)
**Why learn aliasing? A satellite tide appeared to last 62.1 days.**
Text: TOPEX and Jason revisited a place every 9.9156 days. / A main tide repeating about every 12.4 hours appeared as 62.1 days. / Tide models correct this known alias.
Labels: Schematic / Satellite passes
Screen: An orbit inset sits above a visit ruler in days with only the stated interval and apparent-period badges.
Steps: Move a satellite icon past a fixed point twice and attach the repeat interval to the matching passes. [Text 1] > Move the short physical-period tag beside the apparent-period report tag and bracket the contrast. [Text 2] > Reveal the tide-model correction label alongside the report without inventing a recovered map. [Text 3]
Data: E23
Why here: New. The reported long apparent period makes the time-sampling ambiguity consequential in a real measurement programme.
Talk: The roughly 12.4-hour tide period is general knowledge and rounded for the screen. The 62.1 days are the reported apparent period. | The alias is known using additional tide models. | Residual errors remain in maps.

## 83. `blinking-birds` topic 3, analogy, 2.5 min (ends at 130.5)
**Two birds can look alike through a blinking eye.**
Labels: 180 beats/s / 20 beats/s / Flash every 5 ms / Wing height
Remember: Aliasing can make different motions share every recorded value.
Screen: An orange hummingbird and blue large bird face opposite sides of a shared wing-height guide. One eye above, 0–50 ms trace window below.
Steps: Start in darkness and flash at 0, 5, 10 ms and onward, joining each pair of equal wing heights with a yellow guide. > Open the eye continuously and run 100 times slower so nine orange beats fit inside one blue beat. > Preserve the flash dots and draw both paths through them, then lower the birds' opacity while keeping the two traces and dots sharp. [Remember]
Slider: Blink every 5 ms or eyes open. Slow motion 0.25–2×, start 1×. Single blink step +5 ms.
Data: Simulated cosine wing heights, aligned starting phase
Why here: From deck slide 3. The eye is the sampler, the flash is the instant, wing height is signal value and the matching dots are the shared record.
Talk: Count the equal heights at the flashes. | The body and colour would still identify a real bird. | The signal file has only the recorded heights.

## 84. `aliasing` topic 3, definition, 2 min (ends at 132.5)
**Aliasing makes different motions give the same readings.**
Text: At 200 readings/s the Nyquist frequency is 100 Hz. / A 180 Hz cosine and a 20 Hz cosine share every dot.
Labels: Time (ms) / Relative amplitude
Remember: A slow-looking trace can come from a faster physical motion.
Screen: Reuse the birds' dots on a 0–50 ms graph with blue and orange unit cosines on ±1 and a caption lane above.
Steps: Bring the 200 clock badge under the axis and halve it into the 100 Hz boundary in the caption lane. [Text 1] > Fade in the two curves through their common dots while leaving their between-dot shapes distinct. [Text 2] [Remember]
Data: Simulated 180 Hz and 20 Hz zero-phase cosines
Why here: From deck slide 17 and 18. The revealed curves give the false apparent frequency a precise meaning through equality of the observed points.
Talk: A masquerade describes our reading of the file. | The physical vibration has not slowed. | A clock-face calculation explains the shared positions.

## 85. `cosine-proof` topic 3, method, 2.5 min (ends at 135)
**Full turns disappear from sampled cosine values.**
Text: At reading n, 180/200 gives 0.9n turns. / That is n full turns minus 0.1n turns. / Cosine gives the same height for ±0.1n turns.
Labels: Reading index n / Angle in turns
Remember: At the same instants the two zero-phase cosines agree exactly.
Screen: Show a clock face beside two point rows, an index strip 0–10, and the 180 and 20 Hz diagrams from the preceding slide.
Steps: Carry n and the frequency-to-clock ratio from the dots to the expression for 0.9n turns. [Text 1] > Rotate the pointer n full turns back towards its reference and show the equivalent endpoint at −0.1n. [Text 2] > Reflect it to +0.1n on the other side of the horizontal axis and project both endpoints to the equal cosine coordinate. [Text 3] [Remember]
Slider: Index 0–10, start 1.
Data: Simulated 180 Hz and 20 Hz zero-phase cosines, 200 readings/s
Why here: From deck slide 18. Removing full turns and using the even symmetry of cosine explain equality for every reading, beyond a plotted resemblance.
Talk: Cosine is the horizontal coordinate on this clock drawing. | For sine the vertical coordinates have opposite signs at these phases. | Reflecting the angles accounts for that sign flip.

## 86. `wagon-wheel` topic 3, signal, 2 min (ends at 137)
**A filmed wheel can appear to turn backwards.**
Text: A wheel turns forward 22 times per second. / At 24 frames/s it appears to turn at −2 turns/s.
Labels: Real wheel / Filmed wheel / Time (ms)
Remember: The backward motion comes from the spacing of film frames.
Screen: Two rotors with a marked spoke above 0–250 ms strips show actual spoke height and sampled dots on matched ±1 rulers.
Steps: Turn the true wheel clockwise at 22 turns/s in slow motion and trace the real spoke height below. [Text 1] > At 24 frames/s move the filmed wheel one frame at a time, highlighting the small reverse angular displacement. [Text 2] > Raise the camera rate toward 240 and show forward steps of 33° per frame at 240 instead of 30° backwards at 24, with the actual wheel unchanged. [Remember]
Slider: Camera 24–240 frames/s, start 24. Real, Filmed, Overlay.
Data: Simulated 22 turn/s wheel with one marked spoke
Why here: From deck slide 7. A direction reversal gives students a second visible consequence of equal sample positions under different motions.
Talk: Clockwise is positive here. | Twenty-two forward minus twenty-four is minus two apparent turns per second. | Film frames are samples and the example concerns those frames.

## 87. `folding` topic 3, definition, 2 min (ends at 139)
**Folding puts the apparent frequency below the clock boundary.**
Text: fₐ = |f − k fₛ|. f is input, fₛ is clock, k is an integer. / Choose k so fₐ lies from 0 to fₛ/2.
Labels: Input frequency / Apparent frequency
Remember: Find the nearest whole multiple of the clock before taking the distance.
Screen: An accordion ruler spans 0–2,500 Hz with creases every 500 Hz and clock ticks every 1,000 Hz.
Steps: Mark the input and its nearest clock multiple, drawing the distance arrow while the symbols enter the formula. [Text 1] > Fold the ruler at the half-clock creases until the arrow lands in the 0–500 Hz range. [Text 2] [Remember]
Slider: Input 100–2,400 Hz, start 900. Clock fixed at 1,000 readings/s.
Data: Teaching frequency ruler
Why here: From deck slide 19 and 30. The nearest multiple and distance arrows turn the mechanical folding picture into a method.
Talk: A negative difference becomes a positive frequency magnitude. | The rule leaves a boundary tie at the same magnitude. | The following calculations put numbers on those arrows.

## 88. `folding-calculations` topic 3, method, 2.5 min (ends at 141.5)
**One distance rule works for each clock setting.**
Text: 180 at 200: |180 − 200| = 20 Hz. / 900 at 1,000: |900 − 1,000| = 100 Hz. / 1,800 at 1,000: |1,800 − 2,000| = 200 Hz. / 1,800 at 5,000: |1,800 − 0| = 1,800 Hz.
Labels: Input Hz / Clock readings/s
Remember: Unwanted fast motion can appear inside the desired band.
Screen: Four stacked rulers each span just beyond the nearest clock tick and retain their own labelled Hz scale.
Steps: Align 180 with the 200 tick in the first strip and shorten the distance arrow to 20 Hz. [Text 1] > Align 900 with the 1,000 tick in the second strip and carry back the 100 Hz result. [Text 2] > Move the third arrow to the nearest clock multiple at 2,000, then land its 200 Hz result inside the motor band. [Text 3] > Point the final arrow towards zero, keeping 1,800 Hz below the new 2,500 Hz boundary. [Text 4] [Remember]
Data: Teaching cosine input frequencies and clock settings
Why here: From deck slide 20. The same interference at two clocks gives the class a controlled comparison of what the calculation does.
Talk: The nearest multiple can be zero. | At 1,000 the motor's rattle lands inside the desired band. | At 5,000 it is separately represented and still unwanted in this measurement.

## 89. `longer-record` topic 3, limits, 1.5 min (ends at 143)
**Recording longer keeps the same spacing between dots.**
Text: At 200 readings/s, a 180 Hz cosine still looks like 20 Hz.
Labels: Time (s) / Relative amplitude
Remember: More readings at the same slow clock preserve the same ambiguity.
Screen: Over 0–0.25 s and ±1 draw the fixed source and apparent cosine with a duration mask starting at 0.05 s.
Steps: Reveal 0.05 s of the equal dots and keep both candidate source paths under their shared markers. [Text 1] > Extend the mask as far as 0.25 s, revealing more equal dots while the 5 ms gap brace stays fixed. [Remember]
Slider: Duration 0.05–0.25 s, start 0.05; clock fixed at 200 readings/s.
Data: Simulated cosine pair and clock
Why here: From deck slide 12 and 29. Keeping the gap fixed isolates why duration can improve count without changing clock ambiguity.
Talk: A duration increase gives five times as many readings here. | A slow solar logger still cannot reveal rapid ripple by waiting a year. | Protect the input if it must be measured with this clock.

## 90. `filter-why` topic 3, why, 1.5 min (ends at 144.5)
**Why learn anti-aliasing filters? Fast vibration can appear inside the useful band.**
Text: A digital vibration sensor at 4,000 readings/s can show a 3 kHz vibration at 1 kHz. / The maker warns that false readings can enter the useful band.
Labels: Schematic / Input 3 kHz / Output 1 kHz
Screen: A reported sensor signal path sits over two separate frequency rulers labelled input and output.
Steps: Bring a 3 kHz token to the sensor running at 4,000 readings per second and place its apparent 1 kHz token below. [Text 1] > Highlight the output band edge at 1 kHz and stop with the warning beside the marker. [Text 2]
Data: E24
Why here: New. A false reading within a useful band shows why specifying only that band leaves a practical problem.
Talk: The example uses the frequency distance 4 − 3 = 1 kHz. | The article warns about readings, with no reported machine failure. | The next scene puts prevention before capture.

## 91. `dance-door` topic 3, analogy, 1 min (ends at 145.5)
**A doorman screens fast dancers before the photo.**
Remember: Reduce unwanted fast motion before the recorder takes its readings.
Screen: Draw slow dancers and fast dancers approaching a doorway, with a photographer and snapshot tray inside.
Steps: Send both groups towards the entrance and draw slower and faster cadence marks by their feet. > Route most fast dancers away at the door, then flash and preserve the resulting group in the snapshot tray. [Remember]
Data: illustration
Why here: New. Dancers represent components, cadence is frequency, the doorman is the input filter and the flash is the capture clock.
Talk: A doorman can reject individuals completely. | A real filter usually weakens a range of frequencies gradually. | The photographer still determines the moments recorded.

## 92. `filter-definition` topic 3, definition, 2 min (ends at 147.5)
**An anti-aliasing filter reduces fast motion before conversion.**
Text: Keep the desired 0–400 Hz band. / Weaken the 1,800 Hz rattle before the ADC can turn it into a false low frequency.
Labels: Desired band / Unwanted rattle
Remember: Put analogue protection ahead of the original converter clock.
Screen: A 0–2,000 Hz input ruler and a low-pass response, with a separate converter block to the right.
Steps: Carry the desired band marker along the tall part of the response and restore its arrow height near the converter. [Text 1] > Move the rattle marker to 1,800 Hz, shorten it under the low response and send only the remaining arrow onward. [Text 2] [Remember]
Data: Simulated motor and conceptual analogue response
Why here: From deck slide 23 and 30. The filter's position and changing response link the analogy to a physical ordering constraint.
Talk: The filter attenuates rather than rewrites frequency. | Choose the useful band and verify what suppression is achieved around the unwanted component. | Part 7 teaches digital filter design.

## 93. `transition-room` topic 3, method, 2 min (ends at 149.5)
**A real filter needs room to reduce fast motion.**
Text: With B = 400 Hz and fₛ = 1,000 readings/s, fₙ = 500 Hz. / The gap fₙ − B is 100 Hz.
Labels: Band edge B / Nyquist frequency fₙ
Remember: A larger gap can ease the filter transition.
Screen: A 0–1,200 Hz ruler shows a fixed 400 Hz band edge and a moving 400–1,200 Hz half-clock marker.
Steps: Fix the desired edge at 400, carry the 1,000 clock badge into a halve operation and set the 500 Hz marker. [Text 1] > Pull a 100 Hz brace between the edge and marker, then slide the clock to show the brace change. [Text 2] [Remember]
Slider: Clock 800–2,400 readings/s, start 1,000.
Data: Teaching band and clock, schematic response
Why here: From deck slide 15. The horizontal gap puts a visible quantity behind the real-filter requirement.
Talk: B marks the highest desired frequency and fₙ is half the recorder clock. | This gap is a simple design guide. | Verify the response and attenuation in the frequencies that would fold into the desired band.

## 94. `motor-filter` topic 3, signal, 2.5 min (ends at 152)
**Filtering first weakens the motor's false 200 Hz component.**
Text: At 1,000 readings/s, the 1,800 Hz rattle can appear at 200 Hz. / The input filter reduces the rattle before the clock acts.
Labels: Hum / Rattle / Probe sum / Converter output
Remember: Check the strength of the unwanted motion before accepting the stored trace.
Screen: Four matched ±1.5 relative-amplitude strips over 0–20 ms show 100 Hz hum, 1,800 Hz rattle, sum and output.
Steps: Run the first three strips, sample at 1,000 and highlight the 200 Hz component supported by the output dots. [Text 1] > Slide the passing rattle down from 100 % towards 1 %, draw its smaller copy upstream of the clock and update only the converter dot strip. [Text 2] > Show an overlay of the reduced input and its dots, retaining a faint outline of the original sum. [Remember]
Slider: Clock 1,000–20,000 readings/s, start 1,000. Rattle that passes the filter 100–1 % (the deck's 0–40 dB), start 100 %. Four track toggles and overlay. Set simulated playback 0.1–1.5×, start 0.5×.
Data: Simulated 100 Hz hum and amplitude 0.62, and 1,800 Hz rattle, amplitude 0.38, as in the deck, independently varied front-end attenuation
Why here: From deck slide 4 and 23. Repeating the initial four tracks locates the only stage where the 1,800 Hz rattle is still distinct from 200 Hz motion at the chosen clock.
Talk: The filter setting is illustrative rather than a universal requirement. | At higher rates the rattle can appear at its own frequency. | The objective remains the 0–400 Hz band.

## 95. `software-limit` topic 3, limits, 2 min (ends at 154)
**Software cannot identify the original from aliased samples alone.**
Text: A 100 Hz digital low-pass filter passes the apparent 20 Hz component. / Prevent the ambiguity at the input.
Labels: Input 180 Hz / Captured 20 Hz / Digital filter
Remember: After capture, the same stored numbers can support multiple physical explanations.
Screen: Two schematic paths share a 180 Hz input, one protected before capture and one filtered after capture.
Steps: Move the unprotected input through the 200 readings-per-second clock and let the resulting 20 Hz tile pass the digital filter. [Text 1] > On the second path, attenuate the 180 Hz tile upstream of the clock and show the smaller false component downstream. [Text 2] [Remember]
Data: Simulated 180 Hz input and illustrative filters
Why here: From deck slide 21 and 29. Comparing the order of the same operations shows when the unwanted component stops being identifiable from the data alone.
Talk: The digital filter sees a supported 20 Hz component in its pass region. | Outside information can sometimes identify a known interferer. | From the stored sequence alone, removal cannot recover the original unique source.

## 96. `resampling-outline` topic 4, outline, 1 min (ends at 155)
**Move between time grids**
Text: A new time grid may need estimates or fewer values. Protect the slower grid before dropping points.
Screen: Open the grid card to show one pair of blue dots over two time rulers with different tick spacing.
Steps: Bring forward the two rulers and line up their left edges while leaving the later cards at 40%.
Data: illustration
Why here: New. The outline groups estimates between readings and deliberate changes to the recording grid.
Talk: Keep the original time row visible. | Mark where the new clock asks for a value. | Then choose how to produce that value.

## 97. `interp-why` topic 4, why, 1.5 min (ends at 156.5)
**Why learn interpolation? Pulse curves helped estimate beat timing.**
Text: Researchers reduced pulse records from eight volunteers from 64 readings/s. / Curve estimates improved beat timing at 32, 16 and 8 readings/s.
Labels: Schematic / Eight volunteers
Screen: A study path lists original 64 above the three reductions and a generic curve-over-points icon at the side.
Steps: Drop the original 64 tag at the study's starting point and divide its path into three labelled test branches. [Text 1] > Carry the curve icon beside the 32, 16 and 8 branches and reveal the reported improvement at each. [Text 2]
Data: E25
Why here: New. A reported timing improvement shows a purpose for estimating between recorded moments.
Talk: The study involved eight healthy volunteers. | They protected the lower record with a filter before reduction. | Their curve-fitting results establish one specific use.

## 98. `stepping-stones` topic 4, analogy, 1 min (ends at 157.5)
**A plank suggests a path between stepping stones.**
Remember: Interpolation estimates between known readings using a stated rule.
Screen: Two stepping stones stand at different heights above water, with a straight plank and an alternate short step pattern hanging above them.
Steps: Lower the flat plank onto the two stones and place a footprint on it between their positions. > Switch to the step pattern while keeping the stone heights fixed and compare the new footprint height. [Remember]
Data: illustration
Why here: New. Stone positions are observed times and heights, the plank is an estimation rule and the footprint is a proposed value.
Talk: The stones carry both possible paths. | A person tests a plank physically, while we cannot test an unmeasured value using only two dots. | The same anchors can support several rules.

## 99. `interpolation` topic 4, definition, 1.5 min (ends at 159)
**Interpolation estimates a value between known readings.**
Text: We measured 2 V at 0 s and 10 V at 4 s. / At 1 s we need an estimate.
Labels: Time (s) / Voltage (V) / Measured dots
Remember: Label calculated intermediate points as estimates.
Screen: A 0–4 s, 0–12 V plot has blue dots at (0,2) and (4,10), with a dashed vertical guide at 1 s.
Steps: Transfer the two observed time-and-voltage pairs to solid dots and pin their values beside them. [Text 1] > Slide the query guide to 1 s and use an open marker to show an unknown height. [Text 2] [Remember]
Data: Teaching voltage points
Why here: New. The unsolved guide makes the distinction between querying a time and knowing its value.
Talk: The input has no measurement at 1 s. | The estimate needs a rule. | First use a straight line, then use the closest dot.

## 100. `linear-why` topic 4, why, 1.5 min (ends at 160.5)
**Why learn linear interpolation? Researchers joined glucose readings across gaps.**
Text: They spread the difference between the two readings evenly over the missed times. / They suggest marking gaps of 60 minutes or more.
Labels: Schematic
Screen: A report diagram uses two endpoint dots without invented glucose values and a gap-length scale beneath.
Steps: Draw a straight join from the left reading towards the right and place the equal-step guides along the join. [Text 1] > Highlight the 60-minute mark on the separate scale and attach the recommendation as a note. [Text 2]
Data: E26
Why here: New. The study both describes the arithmetic rule and identifies a reason to mark long gaps.
Talk: The drawing describes their method. | Values in the gap are estimates. | Part 4 considers gap handling in records.

## 101. `slope-walk` topic 4, analogy, 1 min (ends at 161.5)
**Even steps along a ramp give even rises.**
Remember: Linear interpolation gives equal rises for equal moves in time.
Screen: A doll moves along a straight plank with four equal floor marks and matching height guides on a wall.
Steps: Align the plank ends to the two stone heights and mark four equal floor intervals beneath it. > Advance the doll one interval and move one of four equal vertical rise blocks onto the first guide. [Remember]
Data: illustration
Why here: New. Floor distance maps to elapsed time, plank height to value and the equal rise blocks to proportional changes.
Talk: A truly straight ramp follows this rule throughout. | A real voltage may curve between measurements. | Now calculate one intermediate height.

## 102. `linear-interpolation` topic 4, definition, 2.5 min (ends at 164)
**Linear interpolation reads a straight line between samples.**
Text: From 0 to 4 s, voltage rises from 2 to 10 V. / At 1 s, use one quarter of the rise. / 2 + (1/4) × (10 − 2) = 4 V.
Labels: Time (s) / Voltage (V)
Remember: Use the starting value plus the elapsed fraction of the change.
Screen: Draw the 0–4 s and 0–12 V graph with blue endpoints at (0,2) and (4,10) and a calculation shelf.
Steps: Set the two solid readings and extend a straight dashed line between them as the chosen rule. [Text 1] > Move the 1 s query one quarter along the 4 s brace and carry that fraction into the expression. [Text 2] > Carry the 8 V rise to the formula, add the 2 V start and drop the open 4 V result at 1 s. [Text 3] [Remember]
Data: Teaching endpoints and query
Why here: New. The movement of a fraction of the total rise supplies the hand calculation and maps its result back to the graph.
Talk: Start at the left reading's level. | A falling line uses a negative change. | We can apply a different rule with the same input points.

## 103. `nearest-why` topic 4, why, 1.5 min (ends at 165.5)
**Why learn the nearest rule? A mining system paired scans with pictures.**
Text: The system corrected about 32 ms of clock shift, leaving under 3 ms. / Each laser scan was paired with the closest camera picture in time.
Labels: Schematic / Camera / Laser scan
Screen: Two clocks feed the camera and scan lanes. A reported-offset card sits between the clocks.
Steps: Move the correction card between the clocks and replace the reported 32 ms shift with the residual offset label. [Text 1] > Draw a pairing arrow between one scan icon and the nearest camera icon without specifying a frame rate. [Text 2]
Data: E27
Why here: New. For matching a scan to an actual image, choosing an existing nearest item can answer the task.
Talk: This report is a preprint. | The team corrected the clock shift before pairing. | The matching rule does not require blending pictures.

## 104. `closest-stop` topic 4, analogy, 1 min (ends at 166.5)
**A traveller chooses the nearer of two stops.**
Remember: Nearest-neighbour interpolation copies a known value from the closest time.
Screen: Two bus shelters stand at opposite ends of four tiled intervals and a traveller stands on the first internal tile.
Steps: Stretch measuring ribbons from the traveller to both shelter doors and leave each ribbon's starting point attached. > Retract the longer ribbon and pin the selected shelter's sign beside the traveller. [Remember]
Data: illustration
Why here: New. Stops are measured times, the traveller is the query and the selected sign is the copied reading.
Talk: On a real route you can also decide based on service. | Here distance in time is the entire rule. | Choose a convention at equal distance.

## 105. `nearest-interpolation` topic 4, definition, 2.5 min (ends at 169)
**Nearest-neighbour interpolation copies the closest reading.**
Text: Query: 1 s. The readings at 0 and 4 s are 1 and 3 s away. / Copy 2 V from 0 s.
Labels: Time (s) / Voltage (V)
Remember: At a tie, state a rule such as choosing the earlier reading.
Screen: Reuse the linear example's endpoints. Under the axis leave room for blue and amber distance arrows from 1 s.
Steps: Slide the guide to 1 s and measure left and right, returning 1 s and 3 s onto the two arrows. [Text 1] > Lift the earlier reading's 2 V tag and lower an open estimate at that height on the 1 s guide. [Text 2] [Remember]
Data: Teaching endpoints (0 s, 2 V) and (4 s, 10 V)
Why here: New. The common inputs make the two estimates directly comparable and let students calculate both methods by hand.
Talk: This rule copies an observed value. | Linear gave 4 V at the same time. | At 2 s our tie convention would copy the earlier value.

## 106. `reduction-why` topic 4, why, 2 min (ends at 171)
**Why learn rate reduction? An activity study used fewer readings.**
Text: The team reduced 512 readings/s to 50, 25 and 13, with filtering first. / Mean activity scores were 0.92, 0.91 and 0.87 respectively.
Labels: Schematic / 25 people
Screen: A pipeline feeds three labelled test rows and three aligned scores on a 0–1 scale.
Steps: Move the 512 rate tile through the filter marker into the three comparison rows, leaving the filters connected. [Text 1] > Slide bars out to the three reported scores and keep each fixed to its tested output rate. [Text 2]
Data: E28
Why here: New. A real rate change prepares students to inspect the order of operations and the task-dependent effect.
Talk: The study assessed 25 people. | The paper reports these filtered versions without a matched unfiltered comparison. | The motor demonstration next is a controlled teaching example.

## 107. `notebook-grid` topic 4, analogy, 1 min (ends at 172)
**A new notebook may have more or fewer slots.**
Remember: An added slot needs an estimate, and removing slots can lose information.
Screen: Show a row of dated labels above two spare paper strips, one with tight slots and one with wider slots.
Steps: Copy all original labels into matching tight slots and leave additional slots open with outlined boxes. > Draw the wider strip underneath and transfer only labels that reach its sparse slots. [Remember]
Data: illustration
Why here: New. The slots represent desired times, filled labels are stored values and empty boxes require a rule.
Talk: The paper analogy only shows changing the grid. | It cannot show why frequencies can appear falsely after dropping values. | Use the signal demonstration for that.

## 108. `upsampling` topic 4, definition, 1.5 min (ends at 173.5)
**Upsampling puts readings on a faster grid.**
Text: Doubling 1 reading/s gives 2 readings/s. / The new times need estimated values.
Labels: Original grid / Faster grid
Remember: New dots are estimates and add no measured detail.
Screen: Two time strips show 0, 1 and 2 s above and 0, 0.5, 1, 1.5 and 2 s below.
Steps: Transfer solid points to identical times on the faster grid, revealing openings halfway between each original pair. [Text 1] > Insert open estimates in the two gaps and leave original points and estimate outlines distinct. [Text 2] [Remember]
Data: Teaching regular grids
Why here: New. Matching colours and outlines distinguish a denser representation from a fresh measurement.
Talk: One common method computes estimates for the new times. | Those values are constrained by what we already know. | The reverse direction needs another kind of protection.

## 109. `downsampling` topic 4, definition, 1.5 min (ends at 175)
**Downsampling puts readings on a slower grid.**
Text: Filter for the new band before keeping every fifth value. / 1,000 readings/s becomes 200, with a 100 Hz Nyquist frequency.
Labels: Old clock / New clock
Remember: Filter first to reduce components that would fold at the lower rate.
Screen: One 0–20 ms strip displays the dense grid and a second strip shows every fifth tick below an indicated filter.
Steps: Pass the old record through the filter block, then connect every fifth filtered dot to its new-grid partner. [Text 1] > Move the quotient of 1,000 ÷ 5 onto the new grid and halve it into the marked 100 Hz boundary. [Text 2] [Remember]
Data: Teaching integer reduction by five
Why here: New. The sequence shows the arithmetic of the new rate and the required protective order in a single path.
Talk: A different ratio can require interpolation as well. | This filter operates on an existing digital file. | Protection for the original capture was analogue.

## 110. `filtered-reduction` topic 4, before_after, 2.5 min (ends at 177.5)
**Filtering before reduction keeps out a false 20 Hz wave.**
Text: Original: 10 Hz at amplitude 0.30 and 180 Hz at amplitude 0.65. / Reducing 1,000 to 200 readings/s can move 180 Hz to 20 Hz.
Labels: Original record / Drop only / Filter then drop / Time (s)
Remember: Protect the new lower rate while the unwanted fast component is still identifiable.
Screen: Use three common 0–300 ms and ±1 relative amplitude axes. Start with a 0–50 ms zoom at the deck’s original span, then widen to show the slow components.
Steps: Draw the original simulated sum and light both component labels beside the first strip. [Text 1] > Keep every fifth dot on the middle path, then overlay the supported 10 plus 20 Hz curve only as an explanation. [Text 2] > Suppress 180 Hz in the dense record on the lower path, then drop dots and compare both outputs at identical scales. [Remember]
Slider: Mode buttons Drop only and Filter then drop; comparison keeps the first path visible.
Data: Simulated 10 Hz sine at 0.30 plus 180 Hz cosine at 0.65. Use ideal prefiltering for the teaching comparison.
Why here: From deck slide 22. The same 10 and 180 Hz mixture splits into two matched reduction paths to show what changes at the new clock.
Talk: A real prefilter can leave residual motion according to its attenuation. | A changed trace by itself does not diagnose a mechanical problem. | The controlled example knows which input component produced the false 20 Hz.

## 111. `different-rates-why` topic 4, why, 1.5 min (ends at 179)
**Why learn about different rates? Wearables can report on different clocks.**
Text: Common AI models can struggle with mixed rates. / One study improved several models by treating fast and slow information separately.
Labels: Schematic / Fast input / Slow input
Screen: Two differently spaced timing rows feed a shared model illustration with a second study path held below.
Steps: Light both timing rows beside the original model and make their unequal spacing explicit. [Text 1] > Reveal the reported alternative as two separate processing paths and retain qualitative result tags. [Text 2]
Data: E29
Why here: New. This study motivates the mixed-clock problem and provides a genuine alternative to a shared grid.
Talk: The abstract and introduction support the qualitative result. | The study handles fast and slow inputs separately. | A shared grid is useful when the task actually needs aligned rows.

## 112. `two-clocks` topic 4, analogy, 1 min (ends at 180)
**Two workers mark the same belt at different times.**
Remember: A shared timing grid gives records from different clocks common comparison times.
Screen: Two workers tap coloured marks onto a moving belt at two regular speeds, with a spare paper grid below the belt.
Steps: Move the belt past both workers and keep each line of marks linked to the time guide above. > Lift the marks onto the spare grid, exposing positions where a worker has no matching original mark. [Remember]
Data: illustration
Why here: New. The workers are independent clocks, their marks are readings and the spare grid is the comparison schedule.
Talk: Assume the workers started together in the drawing. | Real clocks may have an offset or drift. | Align the time bases before comparing values.

## 113. `resampling` topic 4, definition, 2 min (ends at 182)
**Resampling represents existing readings on a new time grid.**
Text: Align the clocks first. / For a shared 2 readings/s grid, a 1 reading/s input needs intermediate estimates.
Labels: Clock A / Clock B / Common grid
Remember: Reduce faster streams with protection before dropping values.
Screen: On 0–2 s time strips draw rows of 1 and 2 readings per second with different shapes and a blank common grid.
Steps: Line up the clock origins and follow matching half-second tick positions from the faster row to the bottom. [Text 1] > Transfer both rows' same-time readings and draw open estimates for the slower row at intermediate times. [Text 2] [Remember]
Data: Teaching grids and aligned origins
Why here: New. The same comparison grid illustrates what alignment solves and where it still needs assumptions about each input.
Talk: Confirm both records refer to the same start time. | If reducing a faster stream, remove unwanted fast components before selecting fewer points. | A joint model can sometimes keep the native clocks.

## 114. `grid-limits` topic 4, limits, 1.5 min (ends at 183.5)
**Protecting a new clock cannot restore the first recording.**
Text: For the original ADC, filter the analogue input first. / For later reduction, filter the stored values before dropping points.
Labels: Original clock / Later clock
Remember: Each clock needs protection before it acts.
Screen: One flow starts at the sensor and ends in two successive grids. A warning tile can enter at either grid.
Steps: Route an unprotected 20 Hz apparent tile past the first clock and hold it among the existing stored dots. [Text 1] > Insert a second filter upstream of the slower grid and show the older false tile can remain in band. [Text 2] [Remember]
Data: Teaching two-clock sequence
Why here: From deck slide 21 and 22. The two protection points show why a correct rate change cannot guarantee a valid acquisition.
Talk: Protect each rate boundary in its own units. | A stored false component might look like desired motion. | If the first record is ambiguous, acquire again under known conditions when possible.

## 115. `budget-outline` topic 5, outline, 1 min (ends at 184.5)
**Budget the measurement**
Text: Verify the timing and accuracy the sensor can deliver. Then budget storage, link capacity and energy.
Screen: Open the memory-chip card into four small drawings for sensor, file, radio and battery.
Steps: Bring forward the linked sensor and file symbols, then underline the radio and battery symbols on the same card.
Data: illustration
Why here: New. The sequence makes performance and resource constraints part of the same measurement decision.
Talk: A clock setting is a request to the system. | Check what the hardware actually delivers. | Then check what happens to the data it sends.

## 116. `phone-why` topic 5, why, 1.5 min (ends at 186)
**Why learn sensor limits? Phones did not keep the same timing.**
Text: Tests of 36 phones and watches across 13 models found different highest rates of the motion sensor. / Under heavy load, arrivals were less regular and activity recognition got worse.
Labels: Schematic / Tested devices
Screen: A wall of phone and watch icons opens onto two report lanes labelled creation and arrival.
Steps: Bring the device count and model count into view beside a row of differing capability badges. [Text 1] > Separate the creation and arrival lanes and move only the arrival lane farther from regular spacing to reflect the reported pattern. [Text 2]
Data: E30
Why here: New. Requested timing and arrivals can differ even when the application appears to be running normally.
Talk: Much of the timing variation appeared at arrival. | Creation time varied less. | The device and the processing load both matter.

## 117. `badge-gate` topic 5, analogy, 1 min (ends at 187)
**A busy gate can release tickets in bunches.**
Remember: A regular request can reach the file at irregular times.
Screen: At an entrance, a metronome issues tickets and a gate queues them before a bin receives them.
Steps: Stamp evenly spaced tickets at the metronome while a closed gate briefly accumulates them. > Open the gate to release a cluster and keep the original stamps legible beside the arrival clock. [Remember]
Data: illustration
Why here: New. Tickets are values, the gate is the delivery path and the two clocks distinguish creation and receipt.
Talk: A gate queue can explain variable arrivals. | A physical sensor also has a maximum response speed. | Inspect the component and the actual logged times.

## 118. `sensor-limits` topic 5, limits, 2 min (ends at 189)
**Check which times the device actually delivered.**
Text: Compare requested timing, creation times and arrival times. / A fast clock setting cannot make a slow sensor respond faster.
Labels: Time (ms) / Requested / Created / Arrived
Remember: Check the sensor response and the gaps in the logged record.
Screen: Three 0–50 ms rows share a clock ruler, with example requests and a separate sensor response strip.
Steps: Start with the requested ticks at 10 ms intervals, then place aligned creation dots and a visibly bunched arrival row. [Text 1] > Draw a slow probe response below a fast input change and keep the fast request ticks fixed. [Text 2] [Remember]
Data: Teaching request and arrival pattern, conceptual sensor response
Why here: New. Students can localise the problem by separating physical response, recording time and delivery time.
Talk: Device timing may be limited by setting, hardware or processing. | Use the real clock tags to check the gaps. | The available rate is only useful inside the sensor's response range.

## 119. `storage-why` topic 5, why, 1.5 min (ends at 190.5)
**Why learn storage budgets? Infant movement needed far fewer values.**
Text: A study reduced 1,248 values/s to 78 with two sensors recording at 13 readings/s. / That was sixteen times fewer values, with no loss for the analysis studied.
Labels: Schematic / Movement study
Screen: Two report counters stand beside sensor icons and a shared strip for total values per second.
Steps: Bring in the original total and move the two selected sensor icons to the 13 readings-per-second card. [Text 1] > Extend comparison bars to their reported totals, then bracket the ratio and label it as study-specific. [Text 2]
Data: E31
Why here: New. The case shows that both the number of measurement streams and their rate can affect storage.
Talk: The two sensors contributed six streams in total. | Six times thirteen gives 78. | The finding concerns the movement classes studied.

## 120. `shelf-boxes` topic 5, analogy, 1 min (ends at 191.5)
**Larger batches fill the shelf faster.**
Remember: Storage grows with the number of readings and the space each reading takes.
Screen: A shelf faces a clock, two labelled sorting bins and bits drawn as blocks inside a box.
Steps: Place one batch of boxes from each bin on the shelf when the clock flips one second. > Repeat for another second and then show a larger box occupying more shelf space for one reading. [Remember]
Data: illustration
Why here: New. Bins are channels, batches are samples gathered over time, and the packed blocks are bits.
Talk: Boxes stand for fixed-length codes. | Files can also contain headers or use compression. | The following calculation describes raw fixed-width values.

## 121. `storage` topic 5, method, 2.5 min (ends at 194)
**Multiply sample count by channels and bits per sample.**
Text: Size in bits = rate × duration × channels × bits/sample. / 1,000 × 2 × 2 × 16 = 64,000 bits = 8,000 bytes.
Labels: Record length / Channels / Bits per sample
Remember: Divide the raw bit total by eight to get bytes.
Screen: Build a two-channel by two-second grid, each cell holding a 1,000-reading batch and a 16-bit code tag.
Steps: Copy one 1,000-reading tile into each time cell, then build the formula from the time and channel labels. [Text 1] > Attach 16-bit tags and transfer the total to a packing tray that groups bits eight at a time. [Text 2] [Remember]
Data: Teaching two-channel 16-bit uncompressed signal
Why here: From deck slide 11. Counting each channel separately turns the deck's sample count into a usable storage decision.
Talk: One channel produces 2,000 samples in two seconds. | Two channels produce 4,000 code words. | Real files may have time tags, headers and padding.

## 122. `link-why` topic 5, why, 1.5 min (ends at 195.5)
**Why learn link capacity? Pluto data took 15 months to arrive.**
Text: New Horizons gathered about 100 times what it could send before flying on. / The last of more than 50 gigabits arrived in October 2016.
Labels: Schematic / Pluto flyby
Screen: A Pluto flyby icon feeds a stored-data pile and a narrow spacecraft-to-Earth link over a July 2015 to October 2016 ruler.
Steps: Move the spacecraft past Pluto and compare the data pile with the portion the link could send at encounter. [Text 1] > Sweep along the 15-month timeline until the final arrival date lights up beside Earth. [Text 2]
Data: E32
Why here: New. A visible queue gives a practical reason to compare how fast data are generated with how fast they can be sent.
Talk: Much of the data involved images. | The same queue argument applies to one-dimensional records. | Make a smaller link calculation with bits per second.

## 123. `narrow-door` topic 5, analogy, 1 min (ends at 196.5)
**A narrow doorway can make a queue grow.**
Remember: When data arrive faster than the link can carry them, unsent data accumulate.
Screen: A stockroom conveyor carries parcels to a doorway with one delivery lane and a row showing the queue.
Steps: Send two parcels towards the doorway in each clock beat while one parcel passes through that beat. > Repeat twice, park the extra parcels in the queue and point to its growing length. [Remember]
Data: illustration
Why here: New. Parcels are bits, incoming parcels show generated throughput and the doorway represents usable transmission capacity.
Talk: Real links send groups of bits. | Their payload rate includes effects of protocol and interference. | Count outgoing payload when you budget the link.

## 124. `data-rate` topic 5, definition, 2 min (ends at 198.5)
**Data rate is how many bits a device produces each second.**
Text: Raw data rate = readings/s × channels × bits/reading. / 1,000 × 2 × 16 = 32,000 bits/s.
Labels: Readings each second / Bits per code
Remember: Count all channels to find the payload your link must carry.
Screen: A one-second window receives two stacks of 1,000 readings and fixed 16-bit tags on each code.
Steps: Move the two per-second stacks into the second bracket and carry each rate and channel number into the product. [Text 1] > Multiply by the fixed code width and feed the tagged 32,000 bits into the outgoing lane. [Text 2] [Remember]
Data: Teaching uncompressed two-channel stream
Why here: New. The product is the live version of the file-size calculation before multiplying by duration.
Talk: This example produces 4,000 bytes per second. | Counting bits and bytes consistently avoids an eightfold link error. | Headers and retransmissions consume extra capacity.

## 125. `link-bandwidth` topic 5, definition, 2 min (ends at 200.5)
**A link has a limited payload capacity.**
Text: Communication bandwidth constrains capacity. Here the usable capacity is 24,000 bits/s and the sensor produces 32,000 bits/s. / The queue grows by 8,000 bits each second.
Labels: Generated / Carried / Waiting
Remember: Budget for usable payload capacity and a margin for overhead.
Screen: A horizontal ruler in thousands of bits/s has an incoming 32 mark and an outgoing 24 mark to a queue.
Steps: Pour the 32 units into one one-second lane and pass 24 through the narrower lane in the same second. [Text 1] > Carry the uncovered 8-unit segment to a queue icon and repeat to show another equal increase. [Text 2] [Remember]
Data: Teaching sustained payload capacity and throughput
Why here: New. Giving the gap a unit connects the informal word bandwidth with the throughput limit needed for planning.
Talk: Radio specifications can use bandwidth to mean a frequency width in hertz. | Here the decision uses usable payload bits per second. | A short burst may fit a buffer even when long-term average throughput is constrained.

## 126. `bird-tag-why` topic 5, why, 1.5 min (ends at 202)
**Why learn energy budgets? Fewer readings can make a battery last longer.**
Text: A paper reports that in earlier work, at 25 values/s, the battery lasted more than twice as long as at 100. / Memory filled four times more slowly.
Labels: Schematic / Earlier study via paper
Screen: Draw a motion-tag icon beside 25 and 100 rate cards, with a battery comparison and memory fill arrow below.
Steps: Attach the second-hand result badge next to the two rate cards and extend the battery comparison beyond twofold. [Text 1] > Trace the reported slower memory fill separately, anchoring it to the change in recording rate. [Text 2]
Data: E33
Why here: New. The reported battery and memory effects are distinct, even though both began with a change to one clock.
Talk: The paper is about bird tags, but it cites the battery result from earlier work by others. | This bird-tag paper itself needed different rates for flight and swallowing. | Useful energy savings depend on the motion the tag must resolve.

## 127. `lamp-shifts` topic 5, analogy, 1 min (ends at 203)
**A lamp can spend part of its time asleep.**
Remember: Less active time can save energy when sleep uses less power.
Screen: A lamp runs above a little clock strip with lit and dark sections and a battery outline.
Steps: Light the lamp for two sections of a ten-section clock strip and leave the other eight dark. > Show a second strip lit for five sections and compare only the glowing lengths on the same ruler. [Remember]
Data: illustration
Why here: New. Lit sections are active time, dark sections are idle time and each cycle is a repeating recording schedule.
Talk: An idle sensor may still draw power. | Waking up may use energy as well. | The activity fraction is only one input to an energy budget.

## 128. `duty-cycle` topic 5, definition, 2 min (ends at 205)
**Duty cycle is the active fraction of a schedule.**
Text: Duty cycle = active time ÷ cycle time. / 2 s active in each 10 s gives 2/10 = 20%.
Labels: Time (s) / Active / Sleep
Remember: Check what events can occur while the device sleeps.
Screen: Two 0–10 s timelines show one continuous cycle and one with an active 0–2 s strip.
Steps: Slide the short active strip onto the full cycle and carry the two lengths into the fraction. [Text 1] > Lay a 20% tag across the active strip and outline the eight seconds available for sleep. [Text 2] [Remember]
Data: Teaching schedule with a 10 s cycle
Why here: New. The fraction lets students use a concrete scheduling measure before discussing energy and missed events.
Talk: Lower duty can benefit devices whose sleep power is small. | Storage and radio transfers can have different schedules. | A brief event can occur during an eight-second gap.

## 129. `pool-why` topic 5, why, 1.5 min (ends at 206.5)
**Why learn timing accuracy? Two thousandths decided swimming gold.**
Text: Munich 1972, 400 m medley: both showed 4:31.98. / The added digits, 4:31.981 versus 4:31.983, decided gold. / The federation later limited times to hundredths.
Labels: Schematic / Official timing
Screen: Two scoreboard rows sit beside a 0–3 ms inset and a separate rule card.
Steps: Place the matching hundredth-second displays on both boards at the same scale and level. [Text 1] > Uncover the thousandths in each row and highlight the reported gap on the inset. [Text 2] > Move the rule card into view and leave the historical finish unchanged. [Text 3]
Data: E34
Why here: New. A recorded difference smaller than other uncertainties motivates separating digit spacing from measurement confidence.
Talk: The dispute concerned what the timing could support. | For scale only, a 0.010 m length difference at about 1.5 m/s is roughly 7 ms per length under that teaching assumption. | This calculation is not a finding about the 1972 pool.

## 130. `offset-ruler` topic 5, analogy, 1 min (ends at 207.5)
**An offset ruler can show many fine marks.**
Remember: Fine markings describe resolution, while agreement with a reference describes accuracy.
Screen: Two stopwatch strips have different tick spacing, and a trusted finish marker sits above both.
Steps: Lay down the reference marker and align two strips with it before showing the ticks. > Slide only the finer strip sideways and freeze its close ticks beside the now mismatched finish line. [Remember]
Data: illustration
Why here: New. Tick spacing is resolution, the finish marker is the reference and the strip offset is a timing error.
Talk: A ruler can have fine divisions even if it starts in the wrong place. | A reference has uncertainty too. | Examine the closest readout relative to that reference.

## 131. `measurement-accuracy` topic 5, definition, 2 min (ends at 209.5)
**Measurement accuracy describes closeness to a trusted value.**
Text: Reference: 10.000 s. Reading: 10.006 s. / Error = reading − reference = +0.006 s.
Labels: Reference / Reading
Remember: Additional digits can describe an offset without making it smaller.
Screen: Expand a 9.995–10.010 s ruler around the finish marker and show a reference ring and a reading cross.
Steps: Pin the ring at 10.000 and land the cross at 10.006, leaving both marks visible. [Text 1] > Stretch a signed bracket, carry the tags into subtraction and return +0.006 s to the gap. [Text 2] [Remember]
Data: Teaching finish times
Why here: New. The measured offset tests accuracy against a reference regardless of the number of displayed digits.
Talk: Positive means this reading is late relative to the reference. | A calibration check can detect an offset. | Next compare the intervals the recorder can distinguish.

## 132. `temporal-resolution` topic 5, definition, 1.5 min (ends at 211)
**Temporal resolution describes how finely time can be distinguished.**
Text: A clock at 1,000 readings/s places readings 1 ms apart. / Closely spaced events can fall in one gap.
Labels: Time (ms) / Reading ticks
Remember: Clock spacing and sensor response both matter for rapid events.
Screen: Use a 0–4 ms timing strip with one dot per integer and two event arrows at 1.2 and 1.7 ms.
Steps: Move the clock count into 1 ÷ 1,000 s and place the resulting 1 ms brace above the tick row. [Text 1] > Drop the two event arrows into the same interval and keep the clock dots still. [Text 2] [Remember]
Data: Teaching event positions and regular clock; actual temporal resolution depends on the chain
Why here: New. Two events inside one interval make time fineness visible without equating it to accurate clock readings.
Talk: Clock spacing is a starting check. | A slow probe can blur events over more than one interval. | The timing origin and reference still need verification.

## 133. `budget-goal` topic 5, goal, 1.5 min (ends at 212.5)
**Budget the whole recording path before choosing hardware.**
Text: Check the sensor, raw file size, usable link capacity and active time against the job.
Labels: Sensor / File / Link / Battery
Remember: A setup can meet the signal requirements and still run out of storage or energy.
Screen: A one-second signal envelope travels past four budget checkpoint boxes toward a file.
Steps: Move the envelope along the sensor and file boxes, leaving a timing tag and code count behind. > Carry it past the radio and battery gates and light all four checks together. [Text 1] [Remember]
Data: Teaching design checklist
Why here: New. The practical decisions combine into one path, which prepares the class for a concrete setup decision in every application.
Talk: Ask how long the device must keep running. | Ask how much data must be transmitted during that time. | Then compare the same checks across use cases.

## 134. `application-outline` topic 6, outline, 1 min (ends at 213.5)
**Choose a setup**
Text: Choose rate, bit depth and input filtering for the physical change you need to measure.
Screen: Open the sixth card above a wrist tag, recorder, fridge, robot and motor on five small cards.
Steps: Raise the five object drawings into a single column of application cards and keep the sixth topic highlighted.
Data: illustration
Why here: New. Five tasks exercise the same design decisions with different measurement aims.
Talk: Keep units attached to the desired quantity. | Choose the necessary time and voltage detail. | Then check the filter position.

## 135. `wearable-why` topic 6, why, 1.5 min (ends at 215)
**Why learn wearable sampling? Over 100,000 wrist records came back.**
Text: UK Biobank recorded wrist acceleration at 100 readings/s for seven days within ±8 g. / 103,712 records came back. The study accepted 96,600 as valid.
Labels: Schematic / UK Biobank
Screen: A wrist sensor drawing sits beside a seven-day strip and two nested study-count bars.
Steps: Attach the rate and range badges to the wrist sensor before advancing the strip through the seven days. [Text 1] > Grow a returned-record bar and a shorter valid-record bar on the same ruler, ending at the reported counts. [Text 2]
Data: E35
Why here: New. A large deployment supplies a real design point while leaving open what different motions would require.
Talk: The range covers acceleration along the measurement axes. | The verified passage does not establish its bit depth. | Choose the recorder settings for a declared movement task.

## 136. `wearable-apply` topic 6, innovate, 2 min (ends at 217)
**Which rate, bit depth and filter fit a wrist motion tag?**
Text: Set the rate from the movement band. / Pick a step small enough for useful motion. / Reduce unwanted fast motion before conversion.
Labels: Wrist / Capture / Motion estimate
Remember: A rate used for everyday movement may miss a short impact.
Screen: A three-axis wrist tag feeds a converter and a movement classifier below three parameter drawers.
Steps: Sort the slow gesture and quick impact icons beside the desired motion band drawer and attach the clock decision. [Text 1] > Pair the smallest desired motion with the range and voltage-step drawer. [Text 2] > Place the filter before the converter, then send the resulting record to the motion estimate. [Text 3] [Remember]
Data: Teaching design reasoning; use the study's 100 readings/s only as a reference design
Why here: New. The wrist example turns a specified motion into three independent equipment requirements without guessing the study's missing code width.
Talk: Do we need arm movement, impacts or both? | Choose span to hold plausible peaks and bits from the smallest useful change. | The onboard filter and battery budget must match the intended mode.

## 137. `audio-why` topic 6, why, 1.5 min (ends at 218.5)
**Why learn audio sampling? Archives specify what copies should keep.**
Text: IASA recommends at least 48,000 readings/s for preservation copies and names 96,000 as a higher rate. / For analogue originals it recommends at least 24 bits.
Labels: Schematic / Preservation guidance
Screen: A physical recording sits beside two recommended rate cards and a separate bit-depth card, with a tape-to-file arrow.
Steps: Slide the 48,000 and 96,000 rate cards onto their labelled positions in the archive guidance strip. [Text 1] > Place the 24-bit card on a different lane under the analogue source and trace the transfer to the file. [Text 2]
Data: E36
Why here: New. Preservation has an explicit reason to specify both time and amplitude detail, beyond choosing ordinary playback quality.
Talk: The source is IASA's archive guidance. | It also notes that 16-bit conversion may be insufficient for damaged discs. | The whistle isolates the choice of clock.

## 138. `whistle-apply` topic 6, apply, 2.5 min (ends at 221)
**Which rate, bit depth and filter fit this audio recorder?**
Text: A 3,500 Hz whistle recorded at 4,000 readings/s appears at 500 Hz. / Choose above 7,000 with margin. Set bits from the needed level detail and filter before conversion.
Labels: Air wave / Recorded dots / Time (ms)
Remember: A false low tone can sound convincing when the true tone exceeded the clock boundary.
Screen: Stack actual pressure shape and sampled dots on matched ±1 relative-pressure axes. Start at the deck’s 0–2 ms zoom, then widen to 0–10 ms to show the apparent trace.
Steps: Draw the fixed 3,500 Hz waveform and the initial recorder dots, then trace the compatible 500 Hz shape through them. [Text 1] > Raise the recorder clock, place the input filter upstream and reveal a separate step ruler that controls stored amplitude detail. [Text 2] [Remember]
Slider: Recorder rate 4,000–40,000 readings/s, start 4,000. Air wave, Recorded dots, Both, Overlay. Simulated motion speed 0.1–1.5×, start 0.5×.
Data: Simulated constant-amplitude whistle, no calibration to pascals
Why here: From deck slide 5 and 26. The familiar false pitch gives the rate choice a direct consequence, and the separate amplitude ruler makes the bit decision visible.
Talk: A 4,000 Hz clock has a 2,000 Hz boundary. | A real system needs an alias-free band covering all sound of interest. | Audio counts become pascals only with calibration. Check saturation and clock drift separately.

## 139. `temperature-why` topic 6, why, 1.5 min (ends at 222.5)
**Why learn temperature monitoring? Vaccine guidance sets a logging interval.**
Text: CDC recommends measuring and recording at least every 30 minutes. / The guidance specifies a buffered probe, for example in glycol.
Labels: Schematic / CDC guidance
Screen: A vaccine refrigerator and an immersed probe connect to a 0–90 minute logging strip with unfilled positions.
Steps: Place four evenly spaced time tags at the left endpoint and each successive 30-minute mark. [Text 1] > Lower the pictured probe into its labelled buffer and connect its cable to the logger. [Text 2]
Data: E37
Why here: New. Here practical guidance makes the monitoring interval and the physical response of the probe part of one design.
Talk: This is the CDC guidance in the verified archive copy. | The buffer can smooth brief air temperature swings in our physical interpretation. | The buffered probe and logging interval describe different operations.

## 140. `temperature-apply` topic 6, apply, 2 min (ends at 224.5)
**Which rate, bit depth and filter fit a fridge logger?**
Text: Follow the required interval. Pick a step that distinguishes meaningful temperature changes. / Match probe smoothing and input filtering to the temperature you need.
Labels: Buffered probe / Logger / Temperature record
Remember: A temperature logger can track the stored load while missing quick swings in air temperature.
Screen: Sketch a fridge with a probe in a bottle, a separate readout and a time ruler. Leave numerical resolution unspecified.
Steps: Connect the buffered probe to the logger's 30-minute timing row and place the step ruler beside the temperature display. [Text 1] > Indicate which fast air changes the buffer can smooth and show the electrical input protection before the converter. [Text 2] [Remember]
Data: Teaching design reasoning based on E37 guidance; no claimed bit depth or cutoff
Why here: New. The probe location and physical smoothing matter alongside the clock and code choices, which distinguishes the fridge from other applications.
Talk: The logged quantity should serve the specific monitoring task. | Choose range and verified accuracy as well as a small enough step. | A buffered probe is separate from the converter's electrical filter.

## 141. `robot-why` topic 6, why, 1.5 min (ends at 226)
**Why learn robot sensing rates? Walking robots combine fast and slow reports.**
Text: Motion sensors report 400–1,000 values/s. / Cameras and laser scanners report about 10 values/s. / A state estimator joins the streams even when slower data arrive late.
Labels: Schematic / Motion / Camera and laser
Screen: Two horizontal message lanes lead to an estimator next to a walking robot diagram.
Steps: Advance dense motion-sensor marks on the upper lane and attach the reported range to its clock badge. [Text 1] > Add spaced camera and laser reports beneath the first row and preserve the time scale. [Text 2] > Move a slow report to the estimator with its original time label still attached. [Text 3]
Data: E38
Why here: New. Concurrent rates and delayed arrival are real ingredients of sensor fusion rather than defects that require one hardware clock.
Talk: The paper describes the HyQ example whose sensors are read 1,000 times per second. | The estimator tracks the robot's condition from multiple measurements. | The source does not report a fall from a low rate.

## 142. `robot-apply` topic 6, innovate, 2 min (ends at 228)
**Which rates, bit depths and filters fit a walking robot?**
Text: Choose a fast motion clock for control and a suitable slower scene clock. / Choose motion resolution for feedback. Filter each input before conversion and keep its time.
Labels: Motion feedback / Scene update / Control
Remember: Align measurement times when fast and slow streams guide the same robot.
Screen: Draw two acquisition paths and an estimator with a time strip beneath each input lane.
Steps: Move a rapid motion reading through its clock markers, then attach the slower scene clock strip with its own original stamps. [Text 1] > Add bit-step rulers to each path and place their input filters before the clocks, then align the reports at the estimator. [Text 2] [Remember]
Data: Teaching design reasoning based on E38; no assumed bit depth or cutoff
Why here: New. This example asks for separate design choices when two instruments support different parts of one decision.
Talk: Consider how much delay feedback tolerates. | The bits and range must distinguish changes relevant to each instrument. | A controller can use late information only if its original time is known.

## 143. `bearing-why` topic 6, why, 2 min (ends at 230)
**Why learn high-frequency monitoring? A bearing fault showed best above 30 kHz.**
Text: At 2,000 rpm the defect repeated about 121 times per second. / The clearest difference between good and damaged bearings was at 30–35 kHz.
Labels: Schematic / Siemens example
Screen: A bearing sketch leads to a repetition-rate clock and a separate frequency strip highlighting 30–35 kHz.
Steps: Turn the bearing sketch slowly and move its reported 121 Hz repetition tag beside the rotor speed badge. [Text 1] > Draw a separate bracket around 30–35 kHz and link it to the reported sensor resonance. [Text 2]
Data: E39
Why here: New. The strongest diagnostic difference can sit far above the defect's repetition rate, giving a direct reason to identify the band before buying a clock.
Talk: The reported band comes from this sensor's resonance. | Our rule implies above 70,000 readings/s to retain a 35 kHz edge, before practical margin. | The running motor example has a different measurement aim and band.

## 144. `motor-apply` topic 6, apply, 2.5 min (ends at 232.5)
**Which rate, bit depth and filter fit this motor test?**
Text: Keep 0–400 Hz. / At 800, equality risks loss. At 1,000, filter the 1,800 Hz rattle. At 5,000, the rattle stays separate. / Choose bits from the smallest useful vibration.
Labels: Rates in readings/s
Remember: Verify attenuation and calibration before interpreting the motor record.
Screen: Set three decision cards over a common 0–2,500 Hz ruler with movable boundaries, a 400 Hz target and a rattle token.
Steps: Bracket the 0–400 Hz desired band and keep its edge fixed through all three rate comparisons. [Text 1] > Place boundaries at 400, 500 and 2,500 Hz. Move the rattle to 200 Hz for 800 and 1,000, and leave it at 1,800 for 5,000. [Text 2] > Snap a code-step ruler to the useful vibration span and retain the appropriate filter placements beside the defensible clocks. [Text 3] [Remember]
Slider: Clock choices 800, 1,000 and 5,000 readings/s, start 800.
Data: Simulated running motor, teaching design choices; no specified production bit depth
Why here: From deck slide 24. Three clocks put the strict boundary, useful transition room and in-band interference into a single acquisition decision.
Talk: Eight hundred leaves no transition room and fails the strict rule. Its unfiltered rattle also appears at 200 Hz. | At 1,000 use verified attenuation at the rattle, which otherwise appears at 200 Hz. | At 5,000 there is more room, and the wider input still needs suitable protection.

## 145. `application-goal` topic 6, goal, 2 min (ends at 234.5)
**The task changes the rate, code and filter choices.**
Text: Wearable: movement band. Audio: audible detail. Fridge: buffered temperature. Robot: feedback delay. Motor: vibration band. / For each, match rate, step and input filtering to the task.
Labels: Rate / Bit depth / Filter
Remember: The measurement aim determines which compromise is acceptable.
Screen: A compact matrix has five application rows and three icons per row for clock, code and input filter. Stack rows on mobile.
Steps: Bring in the five task labels and sweep each row's measurement aim into its first cell. [Text 1] > Align clock, code and filter icons column by column while retaining differences in each row's captions. [Text 2] [Remember]
Data: Teaching comparison of the previous five decisions
Why here: New. A shared comparison returns students to the same decision axes and makes the different measurement goals explicit.
Talk: The wearable and robot both move but have different latency and energy budgets. | The fridge values slow changes, while an archive may retain a wide audio band. | The motor needs enough headroom and a verified response for its actual vibration band.

## 146. `diagnosis-limits` topic 6, limits, 2 min (ends at 236.5)
**A sound recording supports an investigation of the cause.**
Text: Check calibration, mounting, analogue filter response, operating load and a suitable reference recording. / A 20 Hz trace taken at 200 readings/s has multiple possible sources.
Labels: Motor housing / Acquisition evidence
Remember: A physical fault needs evidence beyond the choice of recording clock.
Screen: Place a motor diagram above an evidence board with a low-frequency dot strip beside three supporting evidence slots.
Steps: Move calibration and mounting tags next to the probe, then add response, load and reference tags beside the acquisition path. [Text 1] > Split the 20 Hz record into two possible source cards at 20 and 180 Hz and leave both on the board. [Text 2] [Remember]
Data: Teaching motor evidence checklist and simulation, not a field diagnosis
Why here: From deck slide 25 and 29. The closing application distinguishes a defensible measurement from establishing the cause of the motion.
Talk: A good trace can become evidence when checked against operating conditions. | A 20 Hz record can have multiple origins under a slow clock. | Discuss what an independently measured reference might resolve.

## 147. `close` topic 0, close, 1.5 min (ends at 238)
**A record is shaped before its first number is stored.**
Text: Choose what to keep, when to read it and how finely to store it.
Labels: Signal / Recorded values
Screen: Return to the cover's motor and recorder, with clock, staircase and input filter above the connecting path.
Steps: Start on the cover image, then carry the target-band tag along the filter, clock and step on its way to the numbers. [Text 1] > Hold the signal and file together with the three settings visible on their path.
Data: Teaching summary
Why here: New. Revisiting the opening picture ties the records' strengths and limits to choices students can now make.
Talk: The motor still feels the same physical motion. | Tell me what signal components the recorder should keep. | Part 3 applies time-grid and code choices to spatial grids in images.
