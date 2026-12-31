# Signal Preprocessing and Data Quality

Topic 1: Describe a record in numbers. Take-home: Track the extremes and centre. Use SD for spread. One extreme can move the mean and SD.
Topic 2: Judge signal quality. Take-home: Compare with a reference and repeat. Use SNR to compare powers. Trust needs reasons.
Topic 3: Spot common problems. Take-home: Read the raw list first. Copies, codes, uneven times and capped peaks change every later result.
Topic 4: Fill missing data. Take-home: Mark each blank. Estimate short gaps where neighbours support it. Keep doubtful intervals visible.
Topic 5: Detect outliers. Take-home: Choose a rule and compare its flags. Use context before repairing a flagged reading.
Topic 6: Correct the baseline. Take-home: Subtract a justified baseline. Keep real changes in the measured quantity.
Topic 7: Scale and split. Take-home: Choose units or a reference scale for the task. Consider a split when the operating state changes.
Topic 8: Applications. Take-home: Validate a repair with independent evidence or held-back data. Send unresolved flags for review.

## 1. `preprocessing` topic 0, cover, 1 min (ends at 1)
**Signal Preprocessing and Data Quality**
Screen: A single white card with a blue vibration trace and one amber peak. Place a faint machine silhouette below the trace.
Steps: The machine and trace appear together, with the amber point held above the blue line. > Slide an eraser towards the amber point and stop just before it touches.
Data: illustration
Why here: The stalled eraser poses a decision that stays open until the final slide.
Talk: Would you erase this peak? | We have one point that looks wrong. | Point at the shape just before the rise. | The record itself cannot say whether the machine moved that way. | We will come back with a way to decide.

## 2. `route` topic 0, roadmap, 1 min (ends at 2)
**How we decide whether to change a reading**
Text: Describe a record in numbers / Judge signal quality / Spot common problems / Fill missing data / Detect outliers / Correct the baseline / Scale and split / Applications
Screen: Eight road-map cards on the blue panel. Draw columns, dartboard, gate register, open tile, parcel, scale, ruler, then a review tray.
Steps: The eight drawings appear in order from the columns on the left to the review tray. > Carry the amber peak from the cover to the parcel card, then to the review tray.
Data: illustration
Why here: The route shows why students need a language for judging the record before changing it.
Talk: We start with a few numbers you can calculate by hand. | Look for the amber mark on the parcel card. | The final tray is where we make a decision about keeping or repairing it.

## 3. `why-preprocessing` topic 0, why, 1 min (ends at 3)
**Why should I learn signal preprocessing?**
Text: An alarm uses the readings it receives. / A strange reading could mean a fault or a real event. / Preprocessing checks the record before we decide.
Labels: Illustration / Sensor / Record / Analysis / Decision
Screen: Four stations on one line: a sensor, a strip of blue dots (the record), a grey analysis box, a decision lamp. An empty slot between record and analysis is outlined.
Steps: Send blue dots through the grey box to the green lamp. [Text 1] > Send one amber dot along the same path. Turn the lamp red. [Text 2] > Trace the alert back to the amber dot. > Insert the tray. Copy the dot into it for review. Keep the original and hold the alarm pending. [Text 3]
Data: illustration of the idea; the real cases follow
Why here: States the question of the whole lecture and answers it in one picture: a bad reading travels unnoticed to the decision unless somebody checks the record first.
Talk: Ask the question and wait: why not just use the readings as they are? | The analysis box does exactly what it is told. It does not know where a number came from. | Checking is not the same as deleting. The tray holds the reading for inspection. | This drawing is only the idea. Now five real cases, each with its source.

## 4. `false-spikes` topic 0, why, 1.75 min (ends at 4.75)
**False sensor spikes made an airliner pitch down.**
Text: Qantas 72, 2008: one sensor jumped from 2.1° to 50.6° and back. / Simulated average of two sensors: about 26°. / Spikes 1.2 seconds apart passed the check and the nose pitched down. At least 119 people were injured. Report: spikes. Weak step: outlier rejection (4.2, 4.4).
Labels: Sensor 1 / Simulation / Schematic
Screen: Wing above a 0–60° angle ruler. Separate the three recorded samples from an inset with two simulated inputs.
Steps: Plot the recorded rise and return one second apart in amber. [Text 1] > Freeze the samples. In the inset move a marker halfway between 50.6° and 2.3° to about 26°. [Text 2] > Close the inset. Space two schematic spikes 1.2 seconds apart, pass the second through the gate and tilt the nose down. [Text 3]
Data: E14: recorded sensor 1 values 2.1, 50.625, 2.1 (report section 1.11.4). Average 26° from the report's simulation study with 50.6 and 2.3. The last step is a schematic of the remedy, not a recording
Why here: A real record in which one false reading changed a decision. The average of two sensors was pulled away by one outlier: students meet this again with the mean and the median in topic 1.
Talk: The wing and airflow define the angle. | The average illustrates the simulation. | The check missed this timing pattern. The plotted sample interval is a different quantity.

## 5. `unchecked-offset` topic 0, why, 1.5 min (ends at 6.25)
**An undetected 21° sensor error contributed to a crash.**
Text: Lion Air 610, 2018. The left sensor read about 21° above the right. / An earlier repair left it incorrectly calibrated. One system relied on it alone. / Report: calibration error, not detected. Missing: offset check (4.1, 4.5).
Labels: Left sensor / Right sensor / Schematic
Screen: A sober bench diagram with one angle dial. Blue pointer for the right sensor, amber pointer for the left sensor. No aircraft and no crash scene.
Steps: Show the dial with the blue pointer of the right sensor. > Swing the amber pointer in. It stops 21° above the blue one. Draw the arc between them. [Text 1] > Turn both sensors slowly together. The amber pointer always stays 21° higher. A line leads only from the amber sensor to the flight system. [Text 2] > Bring in a fixed reference mark. The amber pointer misses it by 21° and a check tag stays empty beside it. [Text 3]
Data: E10: about 21° between left and right sensor; the dial and the pointer positions are schematic
Why here: A steady error hides, because every reading looks smooth and plausible. Only a comparison with a reference shows it. This prepares systematic error and offset.
Talk: 189 people died, so we speak about this with respect. | The report lists nine contributing factors. The sensor was not the only cause. | The investigators could not determine that the installation test was performed properly. The test values had not been recorded. | A spike is visible. A constant error is not.

## 6. `smoke-map` topic 0, why, 1.25 min (ends at 7.5)
**A public smoke map corrects its sensors before showing them.**
Text: Raw low-cost PurpleAir sensors read fine dust (PM2.5) about 40% too high in most of the US. / A correction cut the typical error from 8 to 3 µg/m³. / Paper: bias, a systematic error. Missing in the raw data: calibration (4.1, 4.5).
Labels: Raw / Corrected / Reference station / Schematic
Screen: A schematic map with six sensor dots and one reference station. Beside it a vertical PM2.5 ruler with a black reference tick, an amber raw bar 40 % higher and an empty slot for the corrected bar.
Steps: Raise the raw bar 40% above the black tick on the schematic map. [Text 1] > Beside the map shrink a separate study error bar from 8 to 3 µg/m³. Keep the reference still. [Text 2] > Recolour the map and outline a dot with disagreeing channels for review. [Text 3]
Data: E11; schematic map and bars, no real locations
Why here: A real service where preprocessing stands between the sensor and a health decision, with a measured gain.
Talk: The percentage describes bias across much of the US. | The bar shows root mean square error across comparisons. | Disagreement between channels can flag a daily value.

## 7. `ai-needs-checked-data` topic 0, why, 1.25 min (ends at 8.75)
**Does AI make sensor checks unnecessary?**
Text: Sixteen sensors measured six gases over three years. / As the sensors drifted, the model made more mistakes. / Paper: sensor drift. Missing: drift compensation (4.2, 4.5).
Labels: Gas A / Gas B / Trained boundary / Schematic
Screen: A plane with two clouds of dots, blue for gas A and green for gas B, and one fixed black boundary between them. A month counter from 0 to 36 stands above.
Steps: Draw the black boundary between two coloured gas groups at the start. [Text 1] > Advance the counter to 36 months. Slide the groups across the fixed line, turning crossed tags amber. [Text 2] > Trace one amber tag back to its original position. Leave its new position visible. [Text 3]
Data: E13; schematic clouds with two of the six gases, not the study data
Why here: Takes the strongest objection of today's students seriously. The model did not change; its input did.
Talk: A classifier gives a gas a name. | Here the sensor readings drift. | The study reports worse performance. How should we treat unusual readings?

## 8. `ozone-flag` topic 0, why, 1.25 min (ends at 10)
**Then why not simply delete every strange reading?**
Text: October 1983: NASA's processing flagged Antarctic ozone below 180 Dobson units (DU) as doubtful. / The South Pole station showed about 300 DU. Its data were later reported invalid. / The low values were real: the ozone hole. Missing: reference check (4.4).
Labels: 180 DU cutoff / Satellite / South Pole / About 300 DU / Schematic
Screen: Vertical ozone ruler in DU at left with an amber 180 cutoff. Blue satellite marks and a grey South Pole marker share the ruler. A report dated 1985 sits face down at right.
Steps: Draw the empty ozone scale and fix the cutoff line at 180 DU, so that it stays in place for all later marks. > Flag satellite marks below it without moving them. [Text 1] > Place the grey station mark at about 300 DU. Bracket the disagreement. [Text 2] > Open the 1985 paper, then stamp the station mark invalid in 1986. Keep the satellite marks. [Text 3]
Data: E9; schematic locations and readings
Why here: The counterweight to the motor: there the strange reading was false, here it was the discovery. Students see that preprocessing is a decision, not a deletion.
Talk: The flag was a mark of doubt. The team noticed the low values and looked into them. | Their only quick comparison was the South Pole station, and that instrument had been read on the wrong channels. | Farman and colleagues published the ozone loss in May 1985. | On the Qantas flight the strange values were false. Here they were true. Telling them apart is what we learn today.

## 9. `why-five-steps` topic 0, why, 1.25 min (ends at 11.25)
**Why learn the preprocessing steps? They take a large share of real data work.**
Text: In a 2020 survey, people estimated how they spent their working time. / Cleaning took 26% and loading took 19%. / Learn the steps to plan the cleaning work.
Labels: Cleaning / Loading / Other / Schematic
Screen: A clock face used as a ring chart, empty at first. Around it five blank step cards.
Steps: Show an empty ring for the working time of a person and lay five face-down cards beside it. [Text 1] > Fill 26 parts for cleaning and 19 for loading. Shade the rest grey. [Text 2] > Fan the cards out from the cleaning sector. [Text 3]
Data: E23: numbers in the text; the drawing is schematic
Why here: Tells students the steps are the daily work of the job, not a formality.
Talk: 1099 people answered this question. They estimated their own time. | The next picture shows the same work in a kitchen.

## 10. `kitchen-prep` topic 0, analogy, 1 min (ends at 12.25)
**A cook prepares the vegetables before cooking.**
Labels: Wash / Remove / Cut / Cook
Remember: Preparation comes before the main work. It removes what does not belong and keeps what does.
Screen: A kitchen board from the side with a muddy carrot, a bad leaf and good vegetables. An empty pot at the right.
Steps: Rinse the carrot under the tap until the mud is gone. > Lift the bad leaf away. Leave an unusual but healthy tomato on the board. > Cut the vegetables into equal pieces and slide them into the pot. [Remember]
Data: illustration
Why here: The overview of the steps had no everyday picture.
Talk: Washing is like cleaning a record. Equal pieces are like a common scale. | The strange tomato stays: unusual is not the same as bad.

## 11. `preprocessing-cleanup` topic 0, method, 1.5 min (ends at 13.75)
**Preprocessing prepares a record for analysis.**
Text: Denoise and filter (Part 7). / Remove offset and drift. / Handle gaps and outliers.
Labels: Interference / Baseline / Gap and spike / Illustration
Remember: A spike may record a real event. Check its cause before removing it.
Screen: One schematic record on a workbench under three hinged transparent layers, with grey ripple, orange baseline and amber gap and spike marks.
Steps: Show the complete schematic with each transparent layer still lying over the same blue trace. > Lift the grey ripple layer and park it above the bench while the blue shape remains below. [Text 1] > Lift the orange baseline layer in the same direction and return the blue centreline to its reference. [Text 2] > Lift the amber overlay halfway, keeping the gap and spike outlined to leave their treatment open. [Text 3] [Remember]
Data: illustration
Why here: The layers name three different jobs before students start altering a record.
Talk: A filter can target interference. Part 7 develops the method. | A baseline error calls for a reference or model of the baseline. | Gaps and spikes need decisions about what happened at specific times.

## 12. `preprocessing-organisation` topic 0, method, 1.5 min (ends at 15.25)
**Two more steps organise records for analysis.**
Text: Resample, align and scale (alignment in Parts 10 and 12). / Separate artifacts and segment. / Part 5 covers windows.
Labels: Matching clocks / Recording sections / Illustration
Remember: Matching clocks lets us compare sensors at the same instant. Separate sections let us study each operating state.
Screen: Two miniature drawings fill the row. The first shows rulers and two channel strips under a shared time axis. The second shows one strip with a transparent interference layer and a marked change.
Steps: Bring the two channel strips under one clock and stretch their rulers to a common displayed scale. [Text 1] > Peel the translucent interference layer away from the second strip before placing a divider at its marked change. [Text 2] > Keep the resulting sequence of sections in order as the section at the right is moved forward for analysis. [Text 3] [Remember]
Data: illustration
Why here: These two boxes separate matching observations across channels from selecting useful pieces of a record.
Talk: Resampling and alignment are different jobs. Today we put one trace on regular times. | Windows are developed in Part 5 and alignment in Parts 10 and 12. | Artifact separation stays at overview level here. | Next we need numbers that describe what we see.

## 13. `describe-record` topic 1, outline, 1 min (ends at 16.25)
**Describe a record in numbers**
Text: The smallest and largest readings show the range. / The mean gives an equal share. The median gives the sorted middle. / SD measures spread.
Screen: Current road-map card in blue. Draw the eight columns in the card under one horizontal ruler.
Steps: Bring the columns forward from the first road-map card and highlight the current topic.
Data: illustration
Why here: Students can keep one set of readings in view while learning four different questions to ask of it.
Talk: We will keep the same eight readings through this lecture. | Today every bar is a measurement in millimetres per second. | Watch what changes when one reading moves.

## 14. `why-descriptive-statistics` topic 1, why, 1.25 min (ends at 17.5)
**Why learn descriptive statistics? One SD helps to grade heart risk.**
Text: Doctors measure the time between normal heartbeats over 24 hours. / One risk scale uses the spread of those times, called SD. / Learn how one number can describe a day of variation.
Labels: Beat interval / SD / Schematic
Screen: A row of heartbeats with uneven spacing. Below it a ruler for SD from 0 to 150 ms with two marks at 50 and 100.
Steps: Mark each interval between beats with a bar. [Text 1] > Group similar bars over the low end of the SD ruler and more varied bars over the high end. [Text 2] > Fold the row towards its pointer, leaving the interval bars faintly visible. [Text 3]
Data: E24: numbers in the text; the drawing is schematic
Why here: The first statistics slide needs a decision that depends on the number.
Talk: Here more variation is a good sign, which surprises many people. | The numbers are for 24-hour recordings only. It is not a self-test.

## 15. `column-workshop` topic 1, analogy, 2.75 min (ends at 20.25)
**Eight stacks can show size, balance and spread.**
Labels: Shortest stack / Tallest stack / Level line / Middle pair
Remember: Sharing blocks preserves the total. The mean is the height each stack gets when all stacks are equal.
Screen: Eight transparent towers of blocks rise from a workbench, from 2 to 9 blocks. Show the ordered heights 2, 4, 4, 4, 5, 5, 7, 9.
Steps: Start with the eight sorted stacks on the bench. > Light the shortest and tallest stacks from below. > Place a diamond halfway between the tops of the middle pair. Pin it to the side ruler. > Move spare blocks from the tall stacks into the short stacks. Draw a blue line across the equal tops, leaving the diamond below it. > Restore the original outlines and draw distances from the blue line. [Remember]
Data: illustration; blocks represent the assigned teaching values
Why here: Tower heights stand for readings, shared blocks for their sum, the divider for ordered rank, and the upright differences for spread.
Talk: The tallest stack tells you something without telling you where the middle is. | Count the blocks before and after levelling. | Real readings can be negative or fractional. The workbench only uses whole positive blocks.

## 16. `record-extremes` topic 1, definition, 1.75 min (ends at 22)
**The minimum and maximum mark the two extremes.**
Text: Minimum = smallest reading = 2 mm/s. / Maximum = largest reading = 9 mm/s.
Labels: Example (mm/s) / Minimum 2 / Maximum 9
Remember: Extremes tell us whether any reading crossed a limit, but they cannot tell us how often.
Screen: Place eight blue columns at positions 1–8, with heights 2, 4, 4, 4, 5, 5, 7, 9 on a 0–10 mm/s axis. Use outlines as well as colour.
Steps: On arrival all eight columns are visible on the same vertical scale, without either endpoint marked. > Send a ruler from zero up to the first column top it meets, then place the 2 callout next to it. [Text 1] > Bring a ruler down from 10 to the first column top it meets and attach the 9 callout there. [Text 2] [Remember]
Data: synthetic: eight assigned teaching readings in mm/s
Why here: Extreme-value selection is the first operation students can read directly from the common columns.
Talk: Read the smallest and largest values in the original unit. | Two tied peaks would still give one maximum value. | Next we ask what height would hold the same total.

## 17. `record-mean` topic 1, definition, 2.75 min (ends at 24.75)
**The mean is the level height after sharing.**
Text: Mean = sum of readings ÷ count. / 40 ÷ 8 = 5 mm/s.
Labels: Example (mm/s) / Equal height
Remember: Every reading contributes to the mean. The mean can lie between readings even if no sensor recorded that value.
Screen: Show the shared eight columns divided into unit blocks on a 0–10 mm/s axis. Leave room for a total tray and the equation.
Steps: Start with eight separate block columns and an empty tray above the equation line under the plot. > Drop copies of the blocks into the tray and carry the count 40 down to the numerator. > Send one tag from each column to the denominator, where the eight tags compress into the number 8. [Text 1] > Draw the five-unit level and move excess blocks from columns seven and eight into the four short columns. [Text 2] [Remember]
Data: synthetic: shared eight readings
Why here: Conserving 40 blocks explains the division by eight more directly than calling it an average alone.
Talk: The original values still exist. Levelling is the picture of the computation. | Point to the columns already at five. | The sum is 40 and the count is eight. | The next centre uses order instead of the total.

## 18. `record-median` topic 1, definition, 2.75 min (ends at 27.5)
**The median is the middle after sorting.**
Text: Odd count: take the middle. Even count: average the middle pair. / (4 + 5) ÷ 2 = 4.5 mm/s.
Labels: Example (mm/s) / Middle pair
Remember: With an even number of readings, the median can fall between two measured values.
Screen: Keep the same eight column identities and heights. At arrival shuffle their horizontal positions only, with a 0–10 mm/s ruler.
Steps: Start in the order 7, 4, 9, 2, 5, 4, 5, 4 with the markers still attached to their columns. > Each column glides into its ascending position, with tied values retaining their order relative to each other. > Pull brackets from the ends inward until the fourth and fifth columns remain under one open brace. [Text 1] > Carry their top heights to the worked line, then return 4.5 as a diamond between both heights. [Text 2] [Remember]
Data: synthetic: shared eight readings, reordered only on arrival
Why here: The middle two ranks explain why the answer can be a value that nobody measured.
Talk: The sorting is for calculation and does not change recorded time order. | With an even count there is a pair in the middle. | A low or high extreme can move without crossing that pair.

## 19. `record-sd` topic 1, definition, 2.75 min (ends at 30.25)
**Standard deviation (SD) describes spread around the mean of this whole record.**
Text: Departure = reading − mean. / The eight squared departures total 32. / SD = √(mean of squared departures) = √(32 ÷ 8) = 2 mm/s.
Labels: Example / Mean 5
Remember: SD uses squared distances from the mean, so readings on opposite sides cannot cancel.
Screen: Draw the same eight columns on 0–10 mm/s axes. Put a dashed line at 5 and a calculation band with four boxes below.
Steps: Lower the dashed mean line to 5 and extend signed vertical arrows from that line to each column top. [Text 1] > Move copies of the arrows below the plot and turn each into a square with the arrow length as side. > Slide the eight square areas into the first total box to make 32, then divide by eight in the next box. [Text 2] > Turn the mean area of four back into a side of two and mark that distance beside the vertical axis. [Text 3] [Remember]
Data: synthetic: shared eight readings, whole-record population SD
Why here: The square and inverse square-root motions connect a signed departure to a length in the original unit.
Talk: A difference of negative three gives area nine. | Squaring avoids cancellation and gives large departures extra weight. | Here we describe these eight readings as the whole record, so divide by eight. | Two is the root-mean-square distance, not the ordinary mean absolute distance.

## 20. `one-column-moves` topic 1, limits, 2.75 min (ends at 33)
**One tall reading can move the mean and spread.**
Text: Replace 9 with 25 mm/s. The mean rises from 5 to 7. / SD rises from 2 to 6.93. / The median stays at 4.5.
Labels: Example (mm/s) / Same middle pair
Remember: Here changing the largest reading leaves the middle pair in place, so the median stays at 4.5 mm/s.
Screen: Use two stacked copies of the same eight columns on identical 0–26 mm/s axes. Only column eight changes in the lower panel.
Steps: Hold both copies at their original heights while matching their two centre markers and the spread bracket visually. > Raise only the lower eighth column to 25, then slide its blue mean line from 5 to 7. [Text 1] > Hold the median diamond between columns four and five while stretching the spread bracket from 2 to 6.93. [Text 2] [Text 3] [Remember]
Data: synthetic: shared readings and the assigned 25 mm/s variant
Why here: One controlled change separates the effect on the mean and SD from the preserved middle ranks.
Talk: The new reading adds sixteen to the total, so the mean increases by two. | The new last reading is still last after sorting. | SD grows because departures have changed across the whole record. | That will matter when we fill gaps and flag unusual values.

## 21. `quality` topic 2, outline, 1 min (ends at 34)
**Judge signal quality**
Text: Errors can enter anywhere on the signal path. / Compare readings with a reference and repeat the test. / SNR compares the signal with the noise.
Screen: Current road-map card in blue with a dartboard and a time strip under it.
Steps: Move the dartboard and time strip from the topic card into the foreground before the first example.
Data: illustration
Why here: The outline ties repeat measurements, noise and visible record faults to one job.
Talk: A stable-looking record can still be wrong. | We will compare with a reference when one is available. | Then we look at what the record itself can show.

## 22. `why-error-sources` topic 2, why, 1.25 min (ends at 35.25)
**Why learn the sources of error? One cable part made particles look too fast.**
Text: CERN experiment, 2011: neutrinos seemed faster than light. / 2012: a faulty part of the fibre optic timing system explained it. / It helps to know where to search.
Labels: Detector / Fibre / Clock / Schematic
Screen: A signal path from a clock through a fibre to a detector. A stopwatch above it, with a light marker and a neutrino marker.
Steps: Advance the two timing markers until the recorded neutrino time appears earlier. Add a question mark. [Text 1] > Follow the lamp from the clock to the fibre. Outline the faulty element and freeze the stopwatch. [Text 2] > Trace the timing path backwards to the clock and leave the fibre highlighted. [Text 3]
Data: E17: numbers in the text; the drawing is schematic
Why here: Shows that a wrong world-class result came from one part of the chain, so the list of error sources is a search map.
Talk: The apparent speed depended on measured time. | CERN traced the result to the fibre timing system. | Follow the whole measurement path.

## 23. `error-sources` topic 2, method, 1.5 min (ends at 36.75)
**Errors can enter at every step from the machine to the file.**
Text: Sensor: wrong zero, limited range. / Mounting and cable: loose contact, interference. / Converter and storage: rounding, lost or repeated rows.
Labels: Illustration / Sensor / Cable / Converter / File
Remember: To find an error, follow the signal path. Each part leaves its own kind of trace.
Screen: A signal path from left to right: motor, sensor, cable, converter, file. A small blue wave travels along it. An empty strip under each part.
Steps: Send the clean blue wave along the whole path and let it arrive unchanged in the file. > Send it again. The sensor lifts the wave by a fixed step and cuts its top. Leave this shape in the strip below the sensor. [Text 1] > At the cable, one contact opens and adds a spike and a ripple. Leave this shape in the strip below the cable. [Text 2] > At the converter the wave becomes steps. In the file one row is copied and one is lost. Keep all strips visible. [Text 3] [Remember]
Data: illustration
Why here: Gives students a map of causes before they learn to measure quality.
Talk: Every problem of this lecture has a place where it is born. | Rounding is the topic of quantisation in an earlier part. | The Lion Air error sat in the sensor. The Qantas spikes came from the unit that processes the sensor data.

## 24. `why-accuracy-precision` topic 2, why, 1.25 min (ends at 38)
**Why learn accuracy and precision? Hubble’s smooth mirror had the wrong shape.**
Text: Hubble’s mirror was ground to the right smoothness, not the right curve. / The test device was wrong: one lens sat 1.3 mm off. Images were blurry. / Careful work can still be wrong.
Labels: Planned curve / Real curve / Schematic
Screen: A mirror in cross-section with a planned black curve and a blue real curve, the difference strongly enlarged. A star image at the right.
Steps: Sweep a light spot along the smooth blue curve. [Text 1] > Overlay the planned curve. Enlarge the lens displacement of 1.3 mm beside it and blur the star. [Text 2] > Trace the gap between the two curves from centre to edge. [Text 3]
Data: E18: numbers in the text; the drawing is schematic
Why here: Separates the two words with a case in which one was excellent and the other failed.
Talk: The mirror was very smooth. | The testing lens was misplaced. | Smoothness does not measure repeatability. The darts show that next.

## 25. `target` topic 2, analogy, 1.75 min (ends at 39.75)
**A tight group of darts can miss the centre.**
Labels: Centre / Wide group / Tight group
Remember: Dart spacing shows precision. Judging accuracy also requires knowing where the target centre lies.
Screen: Two shuttered dartboards with exposed dart layers. Left offsets −2, 0, +2 rings. Right offsets +2, +2.1, +1.9 rings. Use blue circles and amber crosses.
Steps: On arrival both dartboard shutters are closed, the boards are blank and two groups of darts wait in separate cups below their boards. > Land the three blue darts across the left shutter while keeping its centre hidden from the audience. > Land three amber darts tightly on the right and shrink a bracket around them to show their spread. > Raise both shutters. Draw a line from each group centre to its bullseye and leave both distances visible. [Remember]
Data: illustration; dart locations are example values
Why here: The bullseye is the reference, each dart a repeat, its spread the repeatability, and its group displacement a persistent error.
Talk: Which group repeats its position more tightly? | Once the centres appear we can judge closeness separately. | A real sensor's reference can itself have uncertainty.

## 26. `accuracy-distance` topic 2, definition, 1.75 min (ends at 41.5)
**Accuracy means closeness to a trusted reference.**
Text: Error = reading − reference. / 12 − 10 = +2 mm/s.
Labels: Example / Reference 10 / Reading 12
Remember: A positive error means the reading is high. A smaller absolute error means a closer match.
Screen: Zoom into a horizontal 8–14 mm/s ruler with black reference tick and amber dart-mark reading above it.
Steps: Put the black reference pin at 10 first so students can see what the measurement is judged against. > Land the amber mark at 12 and stretch an arrow from the pin towards it on the same ruler. [Text 1] > Sweep an empty measurement bracket from the 10 tick to the 12 mark before showing the result. > Lift 12 and 10 into the subtraction line and drop the +2 tag onto the arrow. [Text 2] [Remember]
Data: synthetic: illustrative reference and reading
Why here: Students can photograph a complete test for the closeness of a single reading.
Talk: The sign tells the direction of the error. | Absolute error describes the size of the miss. | For repeated readings we will also inspect spread.

## 27. `precision-spread` topic 2, definition, 1.75 min (ends at 43.25)
**Precision means repeated readings agree closely.**
Text: Repeat the test under the same conditions. / Range = maximum − minimum = 12.1 − 11.9 = 0.2 mm/s.
Labels: Example / Same test conditions
Remember: A narrow range supports precision under the same conditions, even when every reading is too high.
Screen: Use a focused 9–13 mm/s ruler with three amber crosses at 11.9, 12.0 and 12.1 and a grey reference at 10.
Steps: Drop the amber crosses one at a time until the three repeats form a visible narrow stack. [Text 1] > Move short end brackets in to touch the two outer crosses and pin the middle cross in place. > Transfer the endpoint values into the range calculation and place the answer back over the group. [Text 2] [Remember]
Data: synthetic: illustrative repeated readings
Why here: A visible narrow range defines repeatability even with all readings away from the reference.
Talk: Precision concerns agreement under the same conditions. | Here range is an easy measure of spread. SD is another. | Precision does not tell us which reference to use.

## 28. `why-error-types` topic 2, why, 1.25 min (ends at 44.5)
**Why learn two types of error? One finger sensor misses more in one group.**
Text: Consider only oximeter readings of 92–96%. / Blood oxygen was below 88% in 11.7% of tests in Black patients and 3.6% in White patients. / Learn to check for patterns in errors.
Labels: Oximeter / Blood test / Schematic
Screen: A finger clip and a blood tube over one oxygen scale from 80 to 100%. Two rows of 100 dots below.
Steps: Bracket 92–96% on the clip scale. [Text 1] > Mark the blood threshold below 88%. Shade about 12 of 100 dots above and 4 below. [Text 2] > Align the two rows at the left and bracket the difference in shaded lengths. [Text 3]
Data: E20: numbers in the text; the drawing is schematic
Why here: A miss that depends on a condition is the essence of systematic error, and it affects people.
Talk: Both groups use the same oximeter interval. | These are rates in the first cohort. | The rates alone cannot show how much scatter each group had.

## 29. `random-error` topic 2, definition, 1.75 min (ends at 46.25)
**Random error changes unpredictably between repeats.**
Text: Subtract the fixed reference of 10 mm/s. / Readings of 12, 8 and 10 give errors of +2, −2 and 0 mm/s.
Labels: Example / Fixed reference
Remember: Random errors may partly cancel when averaged. A few repeats need not give zero mean error.
Screen: Three blue darts line up above one 8–12 mm/s ruler. One black reference sits at 10; a lower line displays signed errors.
Steps: Hold the reference at 10 with the lower ruler empty. [Text 1] > Land darts at 12, 8 and 10 in that order. Copy each signed arrow onto the error ruler. [Text 2] > Mark the zero-length arrow with a dot. The centre happens to be zero here. [Remember]
Data: synthetic: illustrative repeat readings
Why here: A fixed reference makes changing errors visible without confusing them with a real change of speed.
Talk: The signs can vary and the repeated object can stay the same. | Random errors need not sum to zero in a short record. | A longer set may estimate their spread better.

## 30. `systematic-error` topic 2, definition, 1.75 min (ends at 48)
**Systematic error repeats or changes predictably.**
Text: Subtract 10 mm/s. Errors are +1.9, +2.0 and +2.1 mm/s. / Mean error = (1.9 + 2.0 + 2.1) ÷ 3 = +2.0 mm/s.
Labels: Example / Reference 10
Remember: The errors vary slightly around +2 mm/s. Averaging reduces scatter but leaves the common shift.
Screen: Use black reference and three amber crosses at 11.9, 12 and 12.1 on the same magnified 9–13 ruler.
Steps: Land the three crosses on the same side of the reference, leaving separate rows so every cross is legible. [Text 1] > Gather copies of the three signed differences into a single arithmetic mean directly below the crosses. [Text 2] > Carry the mean error back as a long arrow from the reference to the group centre. [Remember]
Data: synthetic: illustrative repeat readings
Why here: The consistent displacement shows why averaging repeats can leave a wrong answer.
Talk: The repeat-to-repeat wiggle is small here. | The main miss is the group displacement. | A bias can also depend predictably on conditions such as temperature.

## 31. `why-reliability` topic 2, why, 1.25 min (ends at 49.25)
**Why learn signal reliability? Three speed sensors stopped agreeing.**
Text: Air France 447, 2009: ice blocked the speed probes. / The measured speeds disagreed and the autopilot disconnected. This began the sequence to the crash. / It helps to decide when a signal can be trusted.
Labels: Speed 1 / Speed 2 / Speed 3 / Schematic
Screen: Three speed dials in a row, needles together. Ice crystals drift towards the probes above them.
Steps: Settle ice on the probes while the three needles initially agree. [Text 1] > Spread the needles apart and switch off the autopilot lamp. [Text 2] > Draw one question mark across the whole group. Leave every needle visible. [Text 3]
Data: E19: numbers in the text; the drawing is schematic
Why here: Reliability is about trust between sources; here the disagreement itself was the warning.
Talk: The report names more causes, including the reaction of the crew. | Agreement between sensors is one of the checks we define next.

## 32. `reliable-record` topic 2, definition, 1.5 min (ends at 50.75)
**A record is reliable when we have reasons to trust it.**
Text: Is it complete? 18 valid of 20 expected readings = 18 ÷ 20 = 90%. / Does it repeat under the same conditions? / Does it agree with a reference?
Labels: Example / Complete / Repeatable / Agrees
Remember: Reliability needs three checks: completeness, repeatability and agreement with a reference. One good result is not enough.
Screen: Three gauges in a row over one record of 20 slots. 18 slots are filled blue, 2 are hollow. Beside them two repeated traces and a black reference mark.
Steps: Fill 18 of 20 slots. Leave two hollow and raise the first gauge to 90%. [Text 1] > Overlay the repeat run and highlight the matching traces. [Text 2] > Slide the reference underneath and bracket the shared miss. [Text 3] > Keep the bracket amber and the matching traces visible. [Remember]
Data: synthetic: 20 slots, 2 empty; schematic traces
Why here: The lesson plan names reliability and no slide said what it is.
Talk: We now know accuracy and precision. Reliability asks for both, and for a complete record. | The 90% here only says how much is present, not how good it is. | How much is enough depends on the decision.

## 33. `why-snr` topic 2, why, 1.25 min (ends at 52)
**Why learn SNR? It supported the first detection of a gravitational wave.**
Text: LIGO detected a gravitational wave in 2015. / Matched-filter SNR was 24. Estimated false alarm rate was below one per 203,000 years. / Learn to compare signal and noise. Our power ratio uses a different definition.
Labels: Noise / Signal / Schematic
Screen: A flat, noisy trace with a short wave of rising speed hidden inside. An SNR gauge beside it.
Steps: Trace the noisy record as the two discs merge above it. [Text 1] > Highlight the short wave and raise the gauge to 24. Hold the rate beside it. [Text 2] > Dim the discs and overlay the wave on the same noise. Keep 24 attached to the detection. [Text 3]
Data: E21: numbers in the text; the drawing is schematic
Why here: Gives SNR a purpose before its formula: it decides whether a claim can be made.
Talk: This is a matched-filter result. | The rate is an estimate. | Our next example uses a simple power ratio.

## 34. `cafe-voice` topic 2, analogy, 2.75 min (ends at 54.75)
**The same voice gets harder to hear in a busy café.**
Labels: Friend / Nearby tables / Listener
Remember: The voice stays the same. More background noise makes it harder to hear. SNR measures this.
Screen: A friend on the left sends a blue pulse ribbon carrying a short word towards a listener at right. Grey wavefront bands come from small café tables. Use no graph axes.
Steps: On arrival the friend and listener face each other across a table. The quiet café tables are visible and the word tile at the listener is blank. > In a quiet café one steady blue ribbon carries “hello” across the table and the listener's word tile becomes clear. > Animate grey wavefronts from two nearby tables while the same blue pulse shape and spacing cross the foreground unchanged. > Add more grey bands until they overlap the whole ribbon near the listener; the word tile falls into indistinct pieces. [Remember]
Data: illustration; silent visual scene
Why here: The blue ribbon is the wanted voice, grey bands are interfering sound, and the listener receives their combination.
Talk: Keep your eye on the blue ribbon. Its size never changes. | The listener's job determines which voice counts as wanted. | A real recording contains mixed sound. The colours let us see components separately.

## 35. `wanted-and-noise` topic 2, definition, 1.5 min (ends at 56.25)
**Noise is unwanted variation in a measurement.**
Text: Observed = wanted signal + noise here. / 3 + (−1) = 2 sample units.
Labels: Example / Wanted signal / Noise / Observed
Remember: In an additive measurement, negative noise lowers a reading and positive noise raises it.
Screen: Use one frozen café pulse cross-section with a blue upward segment of 3 units, grey downward segment of 1 unit and black result ruler.
Steps: Place the blue example segment on zero and highlight its tip at 3 on the small ruler. > Attach the grey segment at the blue tip and let it extend down one unit towards the origin. [Text 1] > Bring the black observation tag to the new endpoint and transfer 2 below the addition. [Text 2] [Remember]
Data: synthetic: illustrative additive samples
Why here: One addition makes the relationship between the two components and the recorded sample explicit.
Talk: What counts as wanted depends on the task. | This example assumes additive noise. | The recorder sees the final value. Simulation gives us both components.

## 36. `signal-power` topic 2, definition, 2.25 min (ends at 58.5)
**Signal power is the mean of squared samples.**
Text: Samples 2, 0, −2, 0 m/s². / Power = (4 + 0 + 4 + 0) ÷ 4 = 2 (m/s²)².
Labels: Example
Remember: Squaring gives equal weight to positive and negative samples of the same size. Power has squared units.
Screen: Four blue stems on a −2 to +2 m/s² ruler above a row of square tiles. A green output box sits under the tiles.
Steps: Show the positive and negative sample stems and circle both zeros without giving the zeros visible height. [Text 1] > Move copies of each stem into its own square, giving the two nonzero samples areas of four each. > Pour those eight unit squares into four equal piles and place the resulting height of two in the output box. [Text 2] [Remember]
Data: synthetic: four teaching samples
Why here: The square areas make it obvious why opposite signs contribute equal power.
Talk: For this course this is average squared amplitude. | Count the zeros in the divisor too. | The squared sample unit here is not watts. | We use the same operation on the unwanted component.

## 37. `power-ratio` topic 2, definition, 1.75 min (ends at 60.25)
**SNR tells how strong the wanted signal is beside noise.**
Text: Signal-to-noise ratio (SNR) = signal power ÷ noise power. / Here every noise sample is one tenth of its signal sample. Noise power = 2 ÷ 100 = 0.02. / SNR = 2 ÷ 0.02 = 100.
Labels: Example
Remember: High SNR means the wanted signal dominates. Low SNR means noise competes with it.
Screen: Blue and grey power tiles at left feed a ratio tray at right. Use separate numeric tags and a schematic area comparison with a 100-cell blue block.
Steps: Hold the previous blue power tile at 2. Show grey copies of the four stems at one tenth height. [Text 1] > Square the grey heights and share their total across four slots. Carry 0.02 to the denominator and 2 to the numerator. [Text 2] > Unfold the blue area into 100 grey units. Return 100 to the result and hold one grey unit beside the block. [Text 3] [Remember]
Data: synthetic: previous four teaching stems scaled by 0.1 for the grey power illustration only
Why here: Dividing powers gives a unitless comparison before students meet the logarithmic scale.
Talk: One means equal average squared strengths. | A larger ratio generally makes the wanted shape easier to see. | The denominator is a power, not the signed noise reading. | Next we learn to read the same ratio in decibels.

## 38. `decibel-ladder` topic 2, method, 1.75 min (ends at 62)
**Every tenfold power ratio adds ten decibels.**
Text: SNR in dB = 10 log₁₀(power ratio). / log₁₀ counts powers of ten. / 10² = 100 gives log₁₀(100) = 2, so 10 × 2 = 20 dB.
Labels: 1 → 0 dB / 10 → 10 dB / 100 → 20 dB / Example
Remember: At 0 dB, signal and noise have equal power. Noise is still present.
Screen: A three-rung ladder with ratio to the left and decibels to the right. Each rung has a single grey comparison cell and a blue 1, 10 or 100 cell inset.
Steps: Set one blue cell beside one grey cell and place the cursor on the bottom rung at 0 dB. [Text 1] > Multiply the blue group by ten while moving the cursor up exactly one rung to 10 dB. [Text 2] > Unfold a blue hundred-cell square at the third rung and transfer its ratio into the formula to give 20 dB. [Text 3] > Hold all three rungs and draw the grey unit beside every blue block to make the denominator visible again. [Remember]
Data: synthetic: mathematical benchmark ratios
Why here: The grouped cells link the compressed dB scale directly to the ordinary numerical ratio.
Talk: Log base ten counts powers of ten. | One is ten to the zero and one hundred is ten squared. | The answer for 20 dB is one hundred times the noise power. | A ratio below one has a negative dB value.

## 39. `motor-trace` topic 2, signal, 2.75 min (ends at 64.75)
**The motor wave gets harder to see as noise grows.**
Text: 25.2 dB gives clear cycles. / At 20 dB the noise power reaches 0.0050. / Near 0 dB the powers are about equal.
Labels: Simulation / Time (ms) / Acceleration (m/s²) / Signal power / Noise power / SNR (dB)
Remember: With signal power fixed, increasing noise power lowers SNR and can obscure repeating cycles.
Screen: A 0–200 ms plot, −4 to 4 m/s². Keep the clean 25 Hz sine as dashed blue, the observed sum as solid black, and the unwanted component as thin grey when revealed. Cards use (m/s²)².
Steps: Begin with the dashed five-cycle sine and the black observation at noise gain 1; show 0.500, 0.00150 and 25.2 dB. [Text 1] > Reveal the grey sample component under an identical ruler and move the gain to about 1.83 for 20 dB and 0.0050 noise power. [Text 2] > Move the gain to about 18.26; the black trace becomes jagged as grey power reaches 0.500 and SNR reaches about 0 dB. [Text 3] [Remember]
Slider: Noise gain slider 1.00–20.00, start 1.00, step 0.01. Snap bookmarks 1.83 and 18.26. Update observed and grey traces, noise power and dB in one frame. Signal power stays 0.500.
Data: synthetic: A; 101 plotted samples, first 100 for power, gain applied to the same seeded noise
Why here: At equal power the visual loss of a clear shape answers what the ratio means for this record.
Talk: The blue sine has the same strength in all slider positions. | Noise gain multiplies amplitude. Its square multiplies power. | At 0 dB the noise can hide a cycle locally. | With real observations, individual components generally need a reference or an estimate.

## 40. `common-problems` topic 3, outline, 1 min (ends at 65.75)
**Spot common problems**
Text: Look for copies, codes, uneven times and capped peaks. / Gaps, outliers and drift each get their own topic next.
Screen: Third road-map card in blue with a time strip that holds a copied row, a code, an uneven step and a flat top.
Steps: Bring the time strip forward from the topic card and light its four marks one after another.
Data: illustration
Why here: Lesson-plan section 4.2 gets its own place in the lecture.
Talk: These problems can be seen in the raw record, before any calculation. | We learn to name them first, then to repair them.

## 41. `why-duplicates` topic 3, why, 1.25 min (ends at 67)
**Why learn about duplicates? Copies can turn an AI exam into a memory test.**
Text: Two famous image sets train and test AI. / 3.3% and 10% of the test images had near copies in the training set. / Without the copies, the tested models lost 9 to 14% of their accuracy.
Labels: Training / Test / Copy / Schematic
Screen: Two trays of picture cards: a large one for training, a small one for the exam.
Steps: Deal cards into the training tray and the exam tray. [Text 1] > Turn over ten exam cards. One lights up together with its twin in the training tray. [Text 2] > Replace the copied exam cards by new pictures. The score bar drops by about a tenth, and its old height stays as an outline. [Text 3]
Data: E26: numbers in the text; the drawing is schematic
Why here: Shows a consequence of duplicates that matters to students who will train models.
Talk: The authors warn that copies may bias the comparison of methods. | The same happens with sensor rows that are stored twice.

## 42. `gate-register` topic 3, analogy, 1.5 min (ends at 68.5)
**A gate register can hold strange lines.**
Labels: Written twice / Unreadable / Uneven times
Remember: Count readable, distinct entries separately. An unreadable line leaves uncertainty about what happened.
Screen: An open visitor book at a factory gate with six handwritten lines: time and name. A guard's pencil lies beside it. A counter shows the number of visitors.
Steps: The guard writes line by line and the counter rises with each line up to six. > Two lines show the same visitor at the same time. A bracket joins them and the counter drops by one. > One line is only a scribble. It gets an amber mark and leaves the count as well. > Move the lines apart to their true times on a clock rail. The spaces between them are uneven. Keep the book beside it. [Remember]
Data: illustration
Why here: Line stands for a stored reading, scribble for an invalid code, clock rail for the time axis.
Talk: Counting lines is not counting visitors. | The guard did not lie. The book is just not clean. | The analogy ends here: a sensor cannot tell us afterwards what it meant.

## 43. `duplicate-reading` topic 3, definition, 1.5 min (ends at 70)
**A duplicate is one measurement stored more than once.**
Text: 2, 4, 9 mm/s give 15 ÷ 3 = 5. / Storing 9 twice gives 24 ÷ 4 = 6. / Check the sensor and time. Count a confirmed copy once.
Labels: Example / Copied row / Time (ms)
Remember: A copy gives one reading double weight. Equal values at different times are not duplicates.
Screen: A table with rows 0, 2, 4, 4 ms and values 2, 4, 9, 9 mm/s. Beside it a balance beam with one block per row and a mean pointer.
Steps: Place the blocks 2, 4 and 9 on the beam. The mean pointer settles at 5. [Text 1] > The row at 4 ms copies itself. A second block 9 lands on the first and the pointer moves to 6. [Text 2] > Compare time and value of the two rows with a bracket. Move the copy into a tray and let the pointer return to 5. [Text 3] [Remember]
Data: synthetic: three readings and one copy
Why here: Duplicates were only named so far. The small sum shows the harm.
Talk: Copies often come from a message that is sent again. | Two rows with the same time but different values need a question to the source, not a quick deletion. | Note how many copies were removed.

## 44. `why-invalid` topic 3, why, 1.25 min (ends at 71.25)
**Why learn about invalid readings? A data set lists people with zero blood pressure.**
Text: A well-known diabetes data set was said to have no missing values. / It holds blood pressure and body mass index values of 0. Both are impossible. / A computer accepts any number.
Labels: Blood pressure / Possible range / Schematic
Screen: A table with a few blood pressure rows, one of them 0. A ruler with a green band for possible values.
Steps: Scan the filled numeric cells without flagging any blanks. [Text 1] > Stop at zero and move the ruler pointer outside the possible band. [Text 2] > Replace the zero with a marked gap and leave its row visible. [Text 3]
Data: E27: numbers in the text; the drawing is schematic
Why here: An impossible value inside a well-known data set, visible to everyone who looks.
Talk: The corrected version of the data set marks these zeros as missing. | A zero is dangerous because it looks like a normal number.

## 45. `invalid-reading` topic 3, definition, 1.5 min (ends at 72.75)
**An invalid reading cannot be a real measurement.**
Text: Some loggers store −999 when a sensor fails. / Mean of 2, 4, 9, −999: −984 ÷ 4 = −246 mm/s. / Mark it as missing: 15 ÷ 3 = 5 mm/s.
Labels: Example / Error code / Sensor range 0–50
Remember: Check the allowed range first. Turn error codes into gaps, never into numbers.
Screen: A vertical ruler for a speed sensor with a green band from 0 to 50 mm/s. Four value cards wait at the left: 2, 4, 9 and −999. A mean display at the right.
Steps: Drop the cards 2, 4 and 9 into the green band. The fourth card falls far below it. [Text 1] > The mean display takes in all four cards and jumps to −246, a speed this sensor cannot give. [Text 2] > Lift the −999 card out and leave a hollow slot. The display returns to 5. Keep the hollow slot visible. [Text 3] [Remember]
Data: synthetic: three readings and the code −999
Why here: Shows why an error code must be found before the first calculation.
Talk: The logger's manual says which codes it uses. | A value outside the sensor range is invalid even when it looks like a normal number. | The South Pole ozone data of the opening were invalid too: wrong channels had been read.

## 46. `why-irregular-times` topic 3, why, 1.25 min (ends at 74)
**Why check sample times? One lost image made a Mars helicopter swing.**
Text: Ingenuity, sixth flight: one camera image was lost. / All later images carried wrong time stamps. The helicopter tilted by more than 20°. / A right value at a wrong time is wrong.
Labels: Image time / Stated time / Schematic
Screen: A helicopter above a row of numbered image cards on a time axis.
Steps: Drop one camera card from the row beneath the level helicopter. [Text 1] > Separate later time tags from their frames. Rock the helicopter through more than 20°. [Text 2] > Highlight each mismatched pair without assigning a time difference. [Text 3]
Data: E31: numbers in the text; the drawing is schematic
Why here: Time stamps are easy to ignore until a machine acts on them.
Talk: One lost image affected later timestamps. | The helicopter landed safely about five metres from the target. | Checking intervals alone can miss incorrect times.

## 47. `irregular-interval` topic 3, definition, 1.5 min (ends at 75.5)
**Irregular sampling means unequal time steps.**
Text: Interval = this time − previous time. / Times 0, 2, 4, 7, 8 ms give intervals 2, 2, 3, 1 ms. / The planned interval is 2 ms.
Labels: Example / Planned times / Recorded times
Remember: Look at the time stamps, not only the values. A plot against row number hides uneven steps.
Screen: Two rails from 0 to 8 ms. Upper rail: planned ticks every 2 ms. Lower rail: recorded dots at 0, 2, 4, 7 and 8 ms. A second small plot uses the row number.
Steps: Stretch a bracket between two neighbouring dots and write its length below. [Text 1] > Walk the bracket along the lower rail. It opens to 2, 2, 3 and 1 ms. [Text 2] > Lower the planned ticks onto the dots. The fourth dot stands 1 ms late. [Text 3] > Copy the dots into the plot against row number. All steps look equal there. Keep both plots. [Remember]
Data: synthetic: five time stamps
Why here: Irregular sampling was repaired later but never defined.
Talk: The Fourier methods in later parts expect equal steps. | A lost row also makes a long interval. | In the next topic we place such samples on a regular time grid.

## 48. `why-saturation` topic 3, why, 1.25 min (ends at 76.75)
**Why learn about saturation? The 2011 earthquake was too strong for the sensors.**
Text: Japan, 2011: the first magnitude estimate was 7.9. It was too low. / Most broad-band seismometers saturated, so the better value was not ready within 15 minutes. / Sensors can fail when needed most.
Labels: Sensor limit / Ground motion / Schematic
Screen: A map strip with several seismometers and one trace with an upper and a lower limit line.
Steps: Send the shock across the stations and show the initial 7.9 estimate. [Text 1] > Flatten the trace at the rails. Run the clock to 15 minutes with the update card blank. [Text 2] > Shade the unknown region beyond the rails and hold the blank card. [Text 3]
Data: E30: numbers in the text; the drawing is schematic
Why here: Saturation at the worst possible moment, documented by the agency itself.
Talk: Most broadband instruments saturated. | The better estimate was unavailable for the warning update. | The agency described other limitations too.

## 49. `ceiling-stamp` topic 3, analogy, 1.5 min (ends at 78.25)
**Tall stamps hit the same ceiling.**
Labels: Input height / Recorded height / Ceiling
Remember: Like a plunger stopped by a ceiling, a saturated sensor cannot record extra height.
Screen: Three vertical plungers with intended heights 0.6, 1.0 and 1.4 on transparent tracks. One horizontal physical ceiling is at 0.8 with strips to record the contact heights.
Steps: On arrival all three plungers rest on the same lower stop, with the shared ceiling visible at 0.8 and the recording strip empty. > Raise the short plunger to 0.6 and let the contact marker record its final position below the ceiling. > Raise the second and third plungers until both strike the bar at 0.8 while ghost arrows show their intended travel. > Carry their contact marks to adjacent slots of one strip so the two different inputs leave equal recorded heights. [Remember]
Data: illustration
Why here: Plunger intentions stand for input sizes, the ceiling for the sensor range and the contact marks for stored values.
Talk: Both tall inputs leave the same mark. | The ghost arrows are what the sensor could not report. | An instrument may cap both positive and negative values.

## 50. `saturation` topic 3, definition, 1.5 min (ends at 79.75)
**Saturation caps readings at the instrument limit.**
Text: Inputs are 1.0 and 1.4 m/s². / Clipping at +0.8 m/s² records both as 0.8 m/s².
Labels: Example / Upper limit / Recorded readings
Remember: A clipped reading gives a bound on the input. The exact height beyond the limit is lost.
Screen: Place two input arrows and two output columns across a 0–1.5 m/s² ruler. Use a common gold line at +0.8.
Steps: Show the two input arrows ending at different heights above the line after both begin at zero. [Text 1] > Lower both output columns until their tops land on the single gold line at exactly the same height. [Text 2] > Transfer their equal outputs into the worked text and grey the excess sections above the limit. [Remember]
Data: synthetic: illustrative instrument ceiling
Why here: Two distinct inputs producing the same observation make the lost information concrete.
Talk: The saturated output marks the range edge. | This is a simple hard cap model. | Above the cap, the exact peaks cannot be read back from these values. | A Mars lander met this limit. We come back to it in the applications.

## 51. `range-test` topic 3, before_after, 1.75 min (ends at 81.5)
**A capped motor trace loses its rounded peaks.**
Text: At ±0.8 m/s², 8 of 21 samples are capped.
Labels: Simulation / Original range / Capped range / Time (ms)
Remember: Flat peaks at the instrument limits suggest clipping. Check the range before interpreting the waveform.
Screen: Stack paired traces of the first 21 A samples with identical 0–40 ms and −1.2 to 1.2 m/s² axes.
Steps: Draw the first cycle in the upper strip and copy it into the lower strip while retaining the timing of each dot. > Bring the two gold lines in to ±0.8 and slide only the eight lower-strip dots outside them to the nearer line. [Text 1] > Hold the original rounded shapes above the capped flats and bracket each affected cluster without drawing replacement curves. [Remember]
Data: synthetic: A first 21 samples with symmetric clipping
Why here: Matching axes show the damage of limited range and why one flat cap cannot reveal the hidden tops.
Talk: Eight points were changed by the simulated range limit. | A flat run at the limit is a useful clue. | For reacquisition we would inspect the range setting and sensor selection.

## 52. `why-visual-inspection` topic 3, why, 1.25 min (ends at 82.75)
**Why look at raw signals? A dinosaur can hide behind normal statistics.**
Text: Researchers built different patterns with matching summaries. / To two decimal places, each has x mean 54.26 and x SD 16.76. / Learn to plot the points. A table can hide a dinosaur.
Labels: Mean / SD / Schematic
Screen: A small table with mean and SD on the left. An empty plot on the right.
Steps: Show the two summary cells beside the empty plot. [Text 1] > Reveal the dinosaur, star and lines in successive complete plots. Keep the rounded cells fixed. [Text 2] > Shrink the plots side by side beneath the unchanged table. [Text 3]
Data: E22: numbers in the text; the drawing is schematic
Why here: The strongest argument for looking: the summary of topic 1 cannot see what the eye sees.
Talk: The data are constructed to prove the point. | Always plot before you calculate.

## 53. `fruit-crate` topic 3, analogy, 1 min (ends at 83.75)
**The label gives the weight. Only a look finds the bad apple.**
Labels: Label / Bad apple
Remember: A summary describes the whole. Look at the raw record to find single faults.
Screen: A closed crate of apples with a label that shows weight and number.
Steps: Read the label on the closed crate. Weight and number are as ordered. > Open the lid and move a lamp over the apples row by row. > The lamp stops at one brown apple in the second row. The label has not changed. [Remember]
Data: illustration
Why here: Visual inspection had no everyday picture.
Talk: The label is not wrong. It answers another question. | The next slide does the same with a motor record.

## 54. `fault-hunt` topic 3, limits, 1.75 min (ends at 85.5)
**The raw record reveals faults a smooth line can hide.**
Text: Two entries share 4 ms. / ERR, a gap and uneven spacing need review. / Check the spike against an event log.
Labels: Simulation / Repeated time / Invalid code / Empty slot / Uneven interval / Sharp spike
Remember: A line can bridge an empty slot or hide duplicate times. Inspect timestamps and codes alongside the plot.
Screen: Show a 0–40 ms, −1.5 to 3.5 m/s² scatter. Under it place a magnified row ledger. Repeat index 2, put ERR at index 4, omit index 5, move index 8 to 17 ms, set index 12 to 3.
Steps: Begin with a thin grey line joining numeric readings. Keep the 24 ms spike visible. > Fade the line to leave blue dots. Open the ledger and fan out both 4 ms entries on leaders anchored to the same time. [Text 1] > Expose ERR and the hollow 10 ms slot. Bracket the unequal intervals around 17 ms. [Text 2] > Mark the 24 ms dot with an amber triangle. Close the magnifier and leave all flags in place. [Text 3] [Remember]
Data: synthetic: altered first cycle of A; fault codes and index edits specified above
Why here: The row ledger exposes time and validity problems that a connected curve can conceal.
Talk: Two readings can share a time stamp without proving they are the same measurement. | ERR and an absent row are different observations. | A single tall point deserves a flag and a look at its context. | Next we consider which blanks might be estimated.

## 55. `gaps` topic 4, outline, 1 min (ends at 86.5)
**Fill missing data**
Text: Find gaps using the time stamps. / Use nearby readings when their shape supports an estimate. / Keep doubtful intervals visible.
Screen: Show the third road-map card with an open tile and two neighbouring values.
Steps: Move its empty tile into the foreground without filling it during the outline.
Data: illustration
Why here: The outline keeps identification, estimation and uncertainty in the same sequence.
Talk: A missing row and a blank value can both leave a gap. | Mark where it is before choosing a method. | A longer gap gives us less information about its interior.

## 56. `why-missing-data` topic 4, why, 1.25 min (ends at 87.75)
**Why learn about missing data? 15,841 COVID cases were left out of the count.**
Text: England, 2020. An automated transfer of COVID-19 results failed. / Daily reports missed 15,841 positive cases in total. / Learn to compare what was sent with what arrived.
Labels: Reported / Missing / Schematic
Screen: Eight daily bars in blue. A conveyor belt carries result cards towards them.
Steps: Move result cards along the belt and drop some through the flap. [Text 1] > Bracket the missing cards together above the daily bars. Show the combined count only. [Text 2] > Align the sent and received stacks and outline the shortfall. [Text 3]
Data: E25: numbers in the text; the drawing is schematic
Why here: A large, official case in which missing entries changed a public number.
Talk: The official statement names a technical problem. | The count covers several days. | Compare totals at both ends.

## 57. `bridge` topic 4, analogy, 1.75 min (ends at 89.5)
**The tiles beside a covered tile give clues.**
Labels: Left tile / Covered tile / Right tile
Remember: Blending nearby tile shades suggests a missing value. Only lifting the cover can confirm the guess.
Screen: Five square mosaic slots in a strip, with fixed left and right tiles in shades numbered 2 and 10. Put an opaque lid over one middle tile and have a tint strip nearby.
Steps: Start with the opaque lid already covering the middle tile. Keep both coloured neighbours exposed. > Slide a copy of the left shade into the clear pocket. Exchange it for the right shade. > Blend the two neighbour shades in the pocket. > Slide the pocket above the centre and lift the lid. Hold the guess beside the actual tile. [Remember]
Data: illustration; tile shades represent candidate readings
Why here: The slots stand for places in the record, visible shades for known values, and the lid for information the observations cannot provide.
Talk: A slot can exist even when its value is unknown. | Copying and choosing an intermediate shade use different assumptions. | Tile colour does not have to change smoothly. Our estimate can miss the hidden colour.

## 58. `unobserved-slot` topic 4, definition, 1.5 min (ends at 91)
**Missing data: we expected a reading, but none was recorded.**
Text: The logger should record every 2 ms. / Recorded times are 0 and 4 ms. / 4 ÷ 2 = 2 intervals. The 2 ms reading is missing.
Labels: Example / Expected time / Recorded time
Remember: A missing reading has an expected time but no value. Never write zero for it: zero is a measurement.
Screen: Two timestamp rails on 0–4 ms. Expected circles at 0, 2, 4, with blue filled recorded circles at 0 and 4 on the lower rail.
Steps: Build the expected rail with three evenly spaced slots before any observations arrive in the lower lane. [Text 1] > Drop the two recorded time stamps beneath their corresponding slots and leave the centre lower ring hollow. [Text 2] > Stretch a 4 ms bracket from the first recorded dot to the second and point to the skipped interior tick. [Text 3] [Remember]
Data: synthetic: illustrative uniform time grid
Why here: The time rails let a student tell a true blank apart from a zero-valued observation.
Talk: The regular 2 ms schedule is known in this example. | A zero reading would occupy the slot and have a valid time stamp. | Some records contain an explicit missing marker instead of omitting the row.

## 59. `why-forward-backward` topic 4, why, 1.25 min (ends at 92.25)
**Why learn forward fill? It is common, and medical experts warn about it.**
Text: Patients leave a drug study early. Their last value is copied to the end. / It is simple and popular. Experts do not recommend it: patients can change. / It helps to know when a copy is safe.
Labels: Last value / Copied / Possible path / Schematic
Screen: A health score over six visits. The patient leaves after visit three.
Steps: Plot three visits and carry the last value flat to visit six. [Text 1] > Draw a dashed possible path away from the copy. [Text 2] > Bracket the distance between the two endings and keep the actual endpoint unknown. [Text 3]
Data: E33: numbers in the text; the drawing is schematic
Why here: Students meet this method everywhere, so they need its assumption more than its recipe.
Talk: The panel discusses forward copying. | Both directions assume something about the gap. | Copying backwards also needs a later observation.

## 60. `scoreboard` topic 4, analogy, 1 min (ends at 93.25)
**A scoreboard shows the last score until a new one arrives.**
Labels: Last score / New score
Remember: Copying the last value works while nothing changes. It hides every change in between.
Screen: A sports scoreboard showing 2 : 1 above a covered playing field.
Steps: Show 2 : 1 and close the field curtain. > Advance the clock. Hold 2 : 1 while a player silhouette celebrates behind the curtain. > Open the curtain and update the board to 3 : 1. [Remember]
Data: illustration
Why here: Forward fill had only a shared picture; the scoreboard shows its assumption.
Talk: The old score was the best information we had. | Backward fill is the opposite: we would write the new score into the past.

## 61. `forward-value` topic 4, definition, 1.5 min (ends at 94.75)
**Forward fill copies the last known reading.**
Text: Readings in mm/s are 2, blank, 10. / Copy 2 mm/s into the gap.
Labels: Example / Earlier reading / Estimated value
Remember: Forward fill assumes little change since the last observation. It can miss a rise that has already started.
Screen: Three tile slots on a left-to-right rail, with blue at 2, hollow in the middle and blue at 10. Estimates use dashed outlines.
Steps: Start with the left tile fixed at 2 and make a dashed copy directly above the original. [Text 1] > Slide the dashed copy one slot to the right and drop it into the blank without moving either observation. [Text 2] > Extend a flat connector between the matching tiles so the constant-value assumption becomes visible. [Remember]
Data: synthetic: illustrative three-slot readings
Why here: One moving copy defines the method through its direction and its constant-value assumption.
Talk: The word forward describes the direction of the copy as time advances. | It can use a past value while new data arrive. | It can hide a rise during the gap.

## 62. `backward-value` topic 4, definition, 1.75 min (ends at 96.5)
**Backward fill copies the next known reading.**
Text: Readings in mm/s are 2, blank, 10. / Copy 10 mm/s into the gap.
Labels: Example / Later reading / Estimated value
Remember: Backward fill assumes the change already happened. A live monitor must wait for the later reading.
Screen: Show the same three tile slots across a left-to-right time rail at t = 0, 1 and 2 s, with a cursor that tracks arrival. Keep the copy arrow hidden.
Steps: Advance the cursor across all three slots. The centre ring stays empty as the 10 tile arrives at t = 2 s. [Text 1] > Move a dashed copy left from the later tile into the centre slot and hold both 10 marks visible. [Text 2] > Add a flat connector only on the right and put a small clock by the right tile to show its later arrival. [Remember]
Data: synthetic: illustrative three-slot readings
Why here: Reversing the copy direction isolates the dependence on a future observation.
Talk: The method must wait for the next observation. | It can suit offline reconstruction when the later state is more relevant. | It can give a false early start to a change.

## 63. `why-interpolation` topic 4, why, 1.25 min (ends at 97.75)
**Why learn linear interpolation? A US laboratory fills short weather gaps with it.**
Text: Oak Ridge weather towers: small gaps, up to 3 hours, get a straight line. / Solar radiation is not well suited: clouds cause sudden jumps. / It helps to use the simplest method where it fits.
Labels: Temperature / Solar radiation / Schematic
Screen: Two weather traces under each other with a gap of three hours in both.
Steps: Draw the smooth temperature trace. A straight line closes its gap. [Text 1] > Do the same for the solar trace. Reveal the hidden values: they jump away from the line. [Text 2] > Set a tick on the temperature gap and a question mark on the solar gap. [Text 3]
Data: E34: numbers in the text; the drawing is schematic
Why here: Shows the method in professional use, together with its limit.
Talk: The authors tested two methods and compared their errors. | The method did not change. The signal decided.

## 64. `straight-fill` topic 4, definition, 2.75 min (ends at 100.5)
**Interpolation estimates a value between known neighbours.**
Text: At time t, estimate x between points (t₁,x₁) and (t₂,x₂). / x=x₁+(x₂−x₁)(t−t₁)/(t₂−t₁). / At 1 s, x=2+(10−2)×¼=4 mm/s.
Labels: Neighbour times t₁, t₂ (s) / Target time t (s) / Values x₁, x₂, x (mm/s) / Example
Remember: Linear interpolation assumes a straight path. A long gap can hide a peak.
Screen: Axes 0–4 s and 0–10 mm/s. On arrival the known dots stand at (0, 2) and (2, 10), as on the fill slides. The second dot then moves to (4, 10). The target stays at t = 1 s.
Steps: Join the blue endpoints at (0,2) and (2,10). Fix a vertical guide at 1 s. Put a dashed green diamond at 6 mm/s on the line. [Text 1] > Stretch the interval by sliding the right endpoint to (4,10). Keep the diamond on the intersection so it falls to 4. > Shade the first second of the four. Copy that fraction and the vertical rise of 8 into the formula. [Text 2] > Return 4 to the diamond. Keep both blue endpoints and the guide visible. [Text 3] [Remember]
Data: synthetic: illustrative endpoints and query time
Why here: The shaded fraction gives the time expression a physical meaning and the result returns to its own point.
Talk: t is the requested time. Its fraction of the way is one quarter here. | x is the estimated value and x₁ and x₂ are the known values. | A straight segment assumes a constant rate between the neighbours. | The next plot puts that assumption against a curved peak.

## 65. `why-mark-gaps` topic 4, why, 1.25 min (ends at 101.75)
**Why mark the gaps first? The fastest-warming region was the one left out.**
Text: One record covered about 5/6 of Earth, missing most of the Arctic. / Filling gaps gave 2.5 times the estimated warming rate for 1997–2012. / Learn to mark where observations are missing.
Labels: Covered / Not covered / Trend / Schematic
Screen: A globe seen from above the pole, blue where data exist and hollow in the Arctic. Two trend arrows beside it.
Steps: Rotate the globe to show gaps across much of the Arctic. Raise the original trend arrow. [Text 1] > Hatch the estimated areas. Draw the second arrow over the same time span with 2.5 times the slope. [Text 2] > Fade the hatching and outline the gaps. Retain both arrows. [Text 3]
Data: E32: numbers in the text; the drawing is schematic
Why here: Moves attention from how many values are missing to where they are missing.
Talk: The study was published in 2013 and covers 1997 to 2012. | Our motor gap is small, but it sits near the peak. That is the same problem.

## 66. `missing-peak` topic 4, signal, 1.75 min (ends at 103.5)
**A blank near the motor peak has two neighbours.**
Text: Hide the 10 ms reading to test a gap. / Use the readings at 8 and 12 ms as neighbours.
Labels: Simulation / Time (ms) / Acceleration (m/s²)
Remember: A missing sample has a known time but unknown height. Mark the gap on the time axis.
Screen: A first-half-cycle scatter on 0–20 ms and −0.1 to 1.1 m/s² axes. Keep the A value at index 5 hidden. Blue observed dots, one hollow time tick.
Steps: Play A sample positions from 0 to 20 ms in 2 ms steps and skip the measurement at index 5. > Draw a hollow ring on the time axis at 10 ms, deliberately leaving its vertical coordinate blank. [Text 1] > Enlarge the neighbouring dots at 8 and 12 ms and leave the rest of the scatter fixed. [Text 2] [Remember]
Data: synthetic: A with index 5 masked
Why here: Seeing the blank at a real time transfers the tile slot to a sampled record.
Talk: Here the expected spacing comes from the 500/s sample schedule. | The ring at 10 ms marks a time only. | We know two boundaries and can now make a short-gap estimate.

## 67. `peak-loss` topic 4, before_after, 2.25 min (ends at 105.75)
**The straight estimate sits below the hidden motor reading.**
Text: Hide 10 ms for testing. / 10 ms is midway between 8 and 12 ms. / Unrounded neighbours average 0.905 m/s². / Hidden reading 0.935 m/s².
Labels: Simulation / Observed / Estimate / Held-back reading
Remember: A straight line can underestimate a curved peak even when only one reading is missing.
Screen: Stack matched 6–14 ms, 0.65–1.05 m/s² zooms of A; use a blue disk for known values, dashed green diamond for estimate and an amber open circle for validation.
Steps: Leave both plots open at 10 ms. Pin blue dots at 8 and 12 ms. [Text 1] > Draw the green chord on the lower plot. Close equal time brackets from both ends to 10 ms. [Text 2] > Grow a dashed diamond at the intersection and attach 0.905. [Text 3] > Uncover the amber ring at 0.935 above it. Join them with a short vertical bracket and retain both marks. [Text 4] [Remember]
Data: synthetic: A index 5 masked, then revealed for validation; compute using unrounded endpoints
Why here: Held-back validation makes a small interpolation error visible on a plausible short gap.
Talk: The method used only the two neighbouring samples. | The held-back value is available because we masked this example deliberately. | Keep the estimate marked so a later peak calculation can distinguish it.

## 68. `why-mean-fill` topic 4, why, 1.25 min (ends at 107)
**Why learn mean and median filling? The quick fix shrinks the spread.**
Text: Some ozone readings were missing. / Filling each gap with the observed mean reduced SD from 33 to 28.7. / Learn how filling changes the spread you report.
Labels: Measured / Filled / SD / Schematic
Screen: Ozone dots spread over a vertical scale with a mean line. A width bracket shows the SD.
Steps: Drop the observed dots around the mean and leave hollow gaps. [Text 1] > Add striped marks on the mean at each gap. Shrink the SD bracket from 33 to 28.7. [Text 2] > Dim the measured dots to expose the stripe of estimates. [Text 3]
Data: E35: numbers in the text; the drawing is schematic
Why here: The damage is invisible in the mean and visible in the SD that students just learned.
Talk: The observed mean stays fixed. | The calculated spread falls. | We do not know the missing measurements.

## 69. `absent-student` topic 4, analogy, 1 min (ends at 108)
**The class average does not tell what the absent student knows.**
Labels: Class average / Absent
Remember: The class average estimates the missing mark. It cannot tell us what the student actually scored.
Screen: Six marks on a classroom board and one empty chair.
Steps: Students place their marks on the board, some high and some low. > One chair is empty. The teacher writes the class average beside the name. > The student returns and shows the real mark, far from the average. Both numbers stay visible. [Remember]
Data: illustration
Why here: The centre value needs a picture that shows why it can be typical and still wrong.
Talk: The average is fair for the class, not for the person. | The same happens when a mean replaces a peak.

## 70. `centre-copy` topic 4, definition, 2.25 min (ends at 110.25)
**Mean fill and median fill replace blanks with a centre.**
Text: Use eight observations. / Mean fill = 40 ÷ 8 = 5 mm/s. / Median fill = (4 + 5) ÷ 2 = 4.5 mm/s.
Labels: Example / Eight observations / New blank
Remember: Mean and median fill ignore when the gap occurred. Neither follows a local rise or fall.
Screen: Keep the eight original teaching columns on a 0–10 mm/s scale, with a ninth ring at the right. Use blue outlines for observations and dashed green for the estimate.
Steps: Show all eight columns in order and a separate new slot with no blue column over it. [Text 1] > Collect a contribution from each blue column for 40 ÷ 8, then move the level at five to the empty slot. [Text 2] > Return the slot to blank, bracket the fourth and fifth ordered columns, and put the halfway mark at 4.5 in the slot. [Text 3] [Remember]
Data: synthetic: shared eight teaching readings plus an extra unobserved slot
Why here: The repeat display shows which readings supply the constant and preserves the eight-reading comparison.
Talk: The extra slot is outside the calculation so we still divide by eight. | This choice uses a summary and ignores timing. | Which centre is more sensitive when the rightmost observation grows?

## 71. `why-fill-limits` topic 4, why, 1.25 min (ends at 111.5)
**Why learn the limits of filling? NOAA measured elsewhere during a long gap.**
Text: November 2022: a volcano stopped the CO₂ record at Mauna Loa. / Until July 2023 the values came from a second site, 21 miles away. / No method recovers what nobody measured.
Labels: Mauna Loa / Maunakea / Schematic
Screen: Two mountains with a measuring station each. A rising wavy CO₂ curve below.
Steps: The curve grows with its yearly wave. Lava cuts the line to the first station and the curve stops. [Text 1] > The second mountain lights up. New points in another colour continue the curve. [Text 2] > Mark the borrowed part with a bracket and the name of its site. [Text 3]
Data: E36: numbers in the text; the drawing is schematic
Why here: The best answer to a long gap was another measurement, which sets the limit of all filling methods.
Talk: Single missing months in this file are interpolated and marked. | For more than seven months they used real measurements from another place.

## 72. `noon-gap` topic 4, limits, 2.25 min (ends at 113.75)
**An eight-hour gap can hide the warmest part of the day.**
Text: Known endpoints at 08:00 and 16:00. / Straight line at noon 25.40 °C. / Actual noon 26.95 °C, about 1.55 °C higher.
Labels: Simulation / Time (h) / Temperature (°C) / Estimate / Held-back values
Remember: Matching both endpoints cannot guarantee a good estimate inside a long gap. A whole peak may be missing.
Screen: Plot B on 0–24 h and 20–28 °C axes. Blue observations outside 08:00–16:00, indices 49–95 hidden. Fix a vertical probe at noon.
Steps: Sweep from midnight to 08:00. Skip the shaded gap and trace from 16:00 to midnight. Pin both boundary readings. [Text 1] > Pull a green dashed cord between the pins. Stop the noon probe where it touches the cord at 25.40 °C. [Text 2] > Replay the hidden orange readings from index 49 to 95. At noon lift a second marker to 26.95 °C, extending a bracket from the fixed green mark. Keep both paths and the 1.55 °C bracket. [Text 3] [Remember]
Data: synthetic: B, mask 47 interior samples between 08:00 and 16:00
Why here: The test shows how an innocuous near-horizontal fill can erase important warm-period behaviour.
Talk: We removed these observations deliberately so we can see the error. | In use we would not know the orange arc. | Keep a long gap open or seek another record when the decision depends on a peak.

## 73. `why-regular-grid` topic 4, why, 1.25 min (ends at 115)
**Why use a regular time grid? A heart does not beat to a sampling clock.**
Text: Times between heartbeats are recorded at uneven intervals. / For some frequency analyses, a medical standard describes estimating values at equal times. / Learn to build the equal steps these methods expect.
Labels: Heartbeats / Regular grid / Schematic
Screen: A heart above two time axes. The upper one is for beats, the lower one has equal ticks.
Steps: Wait for two beats. Drop the interval at the second beat and repeat at each later beat. [Text 1] > Join the interval dots and project estimates onto equally spaced lower ticks. [Text 2] > Lower the comb over both rows. Only the new row fits. [Text 3]
Data: E37: numbers in the text; the drawing is schematic
Why here: A signal that is irregular by nature, so the need is obvious.
Talk: Frequency analysis follows in Part 6. | The new dots are estimates. The original beats stay in the file.

## 74. `time-grid-analogy` topic 4, analogy, 1.5 min (ends at 116.5)
**An organiser makes an even row while keeping the original arrivals.**
Labels: Arrival pegs / New slots
Remember: A late peg misses its slot. Resampling fills the scheduled time without changing the original arrival time.
Screen: A pegboard above a packing rail with five evenly spaced slots. Four pegs line up and the middle peg arrives late. Use a stripe pattern on any new card.
Steps: Start with five blue pegs above the empty rail. > Lower each peg to its actual arrival position. Leave the middle peg right of its slot. > Drop solid blue copies into the four aligned slots. Keep every original peg fixed. > Slide a striped card into the empty middle slot. Advance the complete row beneath the original pegs. [Remember]
Data: illustration
Why here: Pegs stand for observed times, rail slots for target times, and the striped card for a value estimated at a target.
Talk: The original pegs keep their locations. | A new target slot gets its own value. | This organiser shows timing. The data method also estimates a reading.

## 75. `regular-time` topic 4, definition, 1.75 min (ends at 118.25)
**Resampling puts values at a new set of times.**
Text: A regular grid uses equal steps. / 10:10 + 10 min = 10:20. / Estimate the missing value from neighbours.
Labels: Example / New time / Equal step
Remember: A regular grid describes the requested times. It does not mean the sensor actually sampled at those times.
Screen: Use parallel rails from 10:10 to 10:30. On top place observed times 10:10, 10:25 and 10:30; on the bottom put ticks at 10:10, 10:20 and 10:30.
Steps: Anchor both rails at 10:10 and walk a ten-minute bracket along the lower rail twice. [Text 1] [Text 2] > Drop the observed pegs straight to the two exact matches and hold the 10:25 peg on its original upper rail. > Raise a striped 10:20 card from the lower slot and run two thin guides to the observations that bracket it. [Text 3] [Remember]
Data: synthetic: illustrative timestamp rails
Why here: Separating the time grid from the values gives a definition students can use before calculating any interpolation.
Talk: Resampling can use different methods. Here we use linear interpolation when needed. | New times are chosen before estimating values. | An exact match keeps its observed value in this example.

## 76. `room-time-grid` topic 4, before_after, 1.75 min (ends at 120)
**The room logger gets a value at each ten-minute tick.**
Text: Noon is 10 of 15 minutes from 11:50 to 12:05. / 26.798 + (10/15)×(26.954−26.798) ≈ 26.902 °C.
Labels: Simulation / Raw times / Target times / Temperature (°C)
Remember: For uneven times, weight the rise by elapsed time divided by the full interval between observations.
Screen: Stack traces on 11:40–12:20 and 26.7–27.2 °C axes. Use B indices 70–74 and label the middle observation late by 5 min in the upper plot.
Steps: Hold the blue raw dots at their acquisition times. Mark 26.798 at 11:50 and 26.954 at 12:05. > Transfer only exact matches to the lower grid. Join the two upper neighbours with a thin green segment. > Move a guide from 11:50 to noon. Track its intersection with the segment and shade the corresponding fraction of the rise. [Text 1] > Copy that height vertically to the lower noon tick as a dashed diamond at 26.902. Keep the late blue dot fixed. [Text 2] [Remember]
Data: synthetic: B indices 70–74; move index 72 time to 12:05, use linear interpolation for the target
Why here: The before and after make clear how a stable time base can contain an estimated value.
Talk: The elapsed fraction is ten minutes out of fifteen. | Keep the original time stamp and value for audit. | A regular time base is convenient, but cannot add missing evidence.

## 77. `outliers` topic 5, outline, 1 min (ends at 121)
**Detect outliers**
Text: Use a rule to flag a reading. / Compare rules when a very large value changes the statistics. / Use context before changing a flagged point.
Screen: Show the parcel inspection road-map card with one amber triangle carried over from the opening.
Steps: Bring the parcel card forward and leave the marked object in the intake area.
Data: illustration
Why here: The outline separates the numerical flag from the evidence needed to make a repair.
Talk: Today we will apply several rules to one set of readings. | Different rules can disagree. | The flag belongs to the observation until we know more.

## 78. `why-spikes` topic 5, why, 1.25 min (ends at 122.25)
**Why learn about spikes? A tsunami gauge must not wake up for a glitch.**
Text: North Pacific gauges report departures greater than 30 mm of water height from forecast. / A separate 100 mm threshold screens instrument spikes. / Learn why an isolated spike needs checking before an alarm.
Labels: Forecast / Measured / 30 mm / Schematic
Screen: A pressure gauge on the sea floor. Above it a flat trace with a band of 30 mm around the forecast.
Steps: Trace the forecast and open a band 30 mm either side. [Text 1] > Raise a single point beyond the band and bring the 100 mm screening marker beside it. [Text 2] > Hold the point under review between the gauge and report icon. [Text 3]
Data: E28: numbers in the text; the drawing is schematic
Why here: An alarm system whose designers had to handle spikes on purpose.
Talk: The gauge measures pressure. | The distances are expressed as water height. | The two thresholds have different jobs.

## 79. `parcel` topic 5, analogy, 1.75 min (ends at 124)
**An unusually tall parcel goes to a review tray.**
Labels: Usual group / Tall parcel / Review tray
Remember: A tall parcel may contain a lamp. An outlier can be genuine even when it breaks a rule.
Screen: Seven blue parcels and one tall amber parcel wait on the left. A light beam marks the height cutoff above the belt. Put a review tray and folded lamp slip on the right.
Steps: On arrival seven blue parcels and one much taller amber parcel wait at the conveyor entrance. An empty tray is beside the height gate. > Run the blue parcels past the gauge so they leave a narrow set of height marks on its white ruler. > Bring the tall parcel under the gauge and move it sideways into the review tray when it clears the gate. > Unfold the packing slip to show the outline of a tall lamp and keep the intact parcel visible in the tray. [Remember]
Data: illustration
Why here: A parcel height is a reading, the group is its usual context, the gate is a rule and the slip is independent evidence of an expected large event.
Talk: Tall is a reason to check. | The slip can explain why the parcel belongs. | Unlike the parcel, one sample can reflect several overlapping causes.

## 80. `unusual-reading` topic 5, definition, 1.75 min (ends at 125.75)
**An outlier is a value unusually far from the rest.**
Text: Seven readings span 2 to 7 mm/s. / The eighth is 25 mm/s. / Flag it for review.
Labels: Example / Usual group / Flagged reading
Remember: An outlier depends on the comparison group. A value unusual in one group may be ordinary in another.
Screen: Use the same eight columns on a 0–26 mm/s ruler, with the last at 25. Park an empty amber review tray under the ruler.
Steps: Bring up the first seven columns and put a slim bracket around their 2–7 mm/s heights. [Text 1] > Raise column eight to 25 on the same axis and run an arrow from the other group towards its top. [Text 2] > Attach an amber outline to the last column and move a copy of its label into the tray while leaving the column in place. [Text 3] [Remember]
Data: synthetic: shared eight readings with 25 variant
Why here: The detached flag establishes that spotting an unusual value and correcting an error are separate decisions.
Talk: Compare like conditions when deciding what is unusual. | The reading may be right or wrong. | The following rules specify what counts as far.

## 81. `why-thresholds` topic 5, why, 1.25 min (ends at 127)
**Why learn to set a threshold? In one hospital, 9 of 10 checked alarms were false.**
Text: One hospital checked 12,671 heart rhythm alarms. / 88.8% were false. Unsuitable settings were one cause. / Learn how a limit can miss real events too.
Labels: Alarm limit / False / True / Schematic
Screen: A bedside monitor with a movable limit line. A nurse station with a row of ten lamps.
Steps: Light a row of ten lamps as the trace crosses the line. [Text 1] > Dim about nine lamps to illustrate the reported fraction. [Text 2] > In a schematic replay raise the line past the remaining event. Its lamp goes dark too. [Text 3]
Data: E38: numbers in the text; the drawing is schematic
Why here: The threshold is the simplest rule, and its effect on people is easy to see.
Talk: These are checked rhythm alarms. | Settings were one factor. | The last movement illustrates a risk.

## 82. `threshold` topic 5, definition, 2 min (ends at 129)
**A threshold is a cutoff that triggers a flag.**
Text: Let x be the reading. Flag x > 8 mm/s. / 9 mm/s crosses the cutoff.
Labels: Example / Cutoff 8 / Reading x / Test probe
Remember: A threshold rule must say what happens at the limit. The rule x > 8 does not flag exactly 8.
Screen: Eight blue columns at 2, 4, 4, 4, 5, 5, 7, 9 on a 0–10 mm/s ruler. A black gate at 8 spans the columns. A hollow probe follows column eight.
Steps: Slide the gate to 8. Place the hollow probe at the foot of the last column. [Text 1] > Raise the probe to 9. Light an amber flag only as the probe passes 8. Keep the column fixed. [Text 2] > Lower the probe to exactly 8 and extinguish its flag. Return it to 9 and leave the flag on the original reading. [Remember]
Slider: Cutoff slider 0–10 mm/s, start 8. Recheck every value with strict > as the gate moves.
Data: synthetic: shared readings and an illustrative fixed cutoff
Why here: One line establishes which side triggers a flag and what to do at equality for this rule.
Talk: This example is a one-sided cutoff. | A real engineering limit can come from a sensor specification or domain knowledge. | A useful fixed line can still flag a genuine event.

## 83. `why-z-score` topic 5, why, 1.25 min (ends at 130.25)
**Why learn the z-score? It checks the measurements of 8.8 million children.**
Text: Researchers checked children’s heights and weights using modified z-scores. / They flagged 2.7% of measurements. Many high values were probably correct. / Learn to compare with a group and question a flag.
Labels: Typical / Flagged / Schematic
Screen: A bell-shaped crowd of small figures over a z-axis. Limit marks far left and far right.
Steps: Arrange the figures by size against the reference scale. [Text 1] > Highlight marks outside the limits and show the reported fraction. [Text 2] > Move a question mark above the high group. Leave the flags in place. [Text 3]
Data: E39: numbers in the text; the drawing is schematic
Why here: A public health use at large scale that also shows the limit of the rule.
Talk: The same weight can be normal at four years and extreme at two. | A z-score says unusual. It never says wrong.

## 84. `standard-distance` topic 5, definition, 2.25 min (ends at 132.5)
**A z-score counts SDs from the mean.**
Text: z = (reading − mean) ÷ SD. / (9 − 5) ÷ 2 = 2. Positive means above.
Labels: Example / Mean 5 / One SD
Remember: The sign of a z-score gives direction. Its size gives distance in SD units, provided SD is positive.
Screen: Keep eight blue columns on 0–10 mm/s. Put a dashed mean line at 5 and a movable ruler whose unit segment is 2 mm/s.
Steps: Draw a four-unit arrow from the mean line at five to the top of the reading at nine. > Move two equal SD ruler blocks onto that arrow, filling 5→7 and 7→9 without gaps. [Text 1] > Drop the arrow length and the segment size into the equation and return the count 2 to the stacked blocks. [Text 2] [Remember]
Data: synthetic: shared eight readings
Why here: The repeated ruler segment makes the unitless score a count with a direction.
Talk: The reference mean and SD come from these eight readings here. | Negative scores show readings below the mean. | With zero SD the division is undefined, so choose a suitable policy instead.

## 85. `self-masking` topic 5, method, 2.25 min (ends at 134.75)
**A bigger reading can stretch its own measuring ruler.**
Text: Including 25 gives z = (25−7)/6.93 ≈ 2.60, below 3. / Original ruler gives z = (25−5)/2 = 10.
Labels: Example
Remember: An outlier can raise the mean and SD enough to hide from its own z-score.
Screen: Two shared eight-column panels on identical 0–30 mm/s axes. Upper holds 9, mean 5, SD 2. Lower animates 25, mean 7, SD 6.93.
Steps: Start both plots at 9. Pin the upper ruler at mean 5 and SD 2. > Raise the lower 9 to 25. Project a hollow amber copy of 25 onto the upper ruler, retaining the original blue 9. > Slide the lower mean to 7 and stretch each lower interval to 6.93. Mark the three-SD boundary near 27.8 above the candidate. [Text 1] > Count ten short intervals on the upper ruler. Bracket 2.60 long intervals below. Keep both amber tips level. [Text 2] [Remember]
Data: synthetic: shared readings with 9 and 25 variants; fit mean and SD separately within each record
Why here: The supposedly bigger anomaly changes both the reference centre and the ruler used to judge it.
Talk: This illustrates a limit of estimating centre and spread using the candidate itself. | With population SD and only eight readings, no internal score can exceed three. | A stable reference from other data is a different detector.

## 86. `why-iqr` topic 5, why, 1.25 min (ends at 136)
**Why learn the IQR? A US regulation uses it to rate health plans.**
Text: US health plan scores are flagged beyond a quartile by more than 3 × IQR. / The rule leaves them out when it sets the allowed range of scores. / Learn how the middle half sets the limits.
Labels: Scores / Fence / Range / Schematic
Screen: A row of score dots with a box around the middle half and two outer fences. A bracket for the range below.
Steps: Close a box around the middle half and extend each fence three box widths. [Text 1] > Move the outside scores into a separate tray, then draw the range of the scores that remain. [Text 2] > Replay with one outside dot farther away. Keep the middle ranks fixed. [Text 3]
Data: E40: numbers in the text; the drawing is schematic
Why here: A formula from this lecture stands in a law.
Talk: The rule uses three IQRs. | Our worked example uses 1.5. | The multiplier changes which scores pass.

## 87. `parcel-ranks` topic 5, analogy, 2 min (ends at 138)
**Sorting parcels gives fixed places to compare.**
Labels: Ordered parcels / Middle marker / Distance tags
Remember: Sorting parcels finds the middle height. Sorting distances from that height gives a measure of spread.
Screen: Eight unequal parcels wait on the conveyor left of an empty shelf. Park three separators beside its rank rail and a tape above an empty distance rail.
Steps: On arrival the eight parcels wait on the conveyor and the inspection shelf is empty, with three movable separators parked at the left. > Walk the parcels from the conveyor onto the shelf in increasing height and slide three separators across their rank rail. > Attach a tag to each parcel by stretching a tape from the shelf's middle-height marker to its top. > Sort the detached lengths on a second rail so a new middle can be found without taking the parcels off the shelf. [Remember]
Data: illustration
Why here: The ranked shelf stands for ordered readings, the section dividers for cut values and each tape length for distance from the middle height.
Talk: Growing the last parcel can leave the middle ranks unchanged. | The spacing along the shelf shows order, not time. | Rules for the exact cut between ranks can differ.

## 88. `quartiles` topic 5, definition, 3.25 min (ends at 141.25)
**Quartiles mark quarter positions in sorted data.**
Text: Here rank = 1+(count−1)×fraction. / Q1=4 and Q2=4.5 mm/s. / Q3 rank = 1+7×0.75 = 6.25. / Q3=5+¼×(7−5)=5.5 mm/s.
Labels: Example (mm/s) / Rank 2.75 / Rank 6.25
Remember: A fractional rank lies between sorted positions. Use its fractional part to interpolate between their values.
Screen: Keep the eight shared columns on 0–10 mm/s. Place rank marks 1–8 above them and guide lines at ranks 2.75, 4.5 and 6.25.
Steps: Draw the rank rail from 1 to 8. Highlight its seven gaps in blue. [Text 1] > Divide the rail into quarters. Drop guides to the two equal 4s at rank 2.75 and the middle pair at rank 4.5. [Text 2] > Move the last guide to 6.25 as the rank calculation appears. Join tops six and seven by a thin amber segment. [Text 3] > Trace a quarter of that segment and project the intersection sideways to 5.5 mm/s. Keep position and height on separate axes. [Text 4] [Remember]
Data: synthetic: shared readings, linearly interpolated sample quartiles
Why here: The exact rank positions and neighbouring heights show why this convention gives 5.5 for Q3.
Talk: The groups are conceptual when values tie or ranks fall between readings. | Q2 is the median, here 4.5. | Some textbooks use a different convention, so state yours.

## 89. `iqr-width` topic 5, definition, 2.25 min (ends at 143.5)
**The IQR measures the width of the middle half.**
Text: Interquartile range = Q3 − Q1. / 5.5 − 4 = 1.5 mm/s.
Labels: Example / Q1 lower quartile / Q3 upper quartile
Remember: The IQR ignores how far the most extreme readings extend beyond the quartiles.
Screen: Keep the eight blue columns visible beside a vertical ruler. Use two thick dividers at 4 and 5.5 and a pale band between.
Steps: Raise the bottom divider to Q1 and lower the top divider to Q3 while the column heights stand fixed. [Text 1] > Bring the two numbers into the subtraction beneath the plot and grow a bracket only across the middle band. > Tag that bracket with 1.5 mm/s while the tallest column remains well above it. [Text 2] [Remember]
Data: synthetic: shared readings
Why here: A bracket between cut heights distinguishes the width in value units from the count of readings between ranks.
Talk: Q1 and Q3 are the two outer quartiles. | IQR is a spread in mm/s here. | A rule can use that width to build review boundaries.

## 90. `quartile-fences` topic 5, method, 2.25 min (ends at 145.75)
**The upper IQR fence stays below both tall readings.**
Text: Flag readings outside the fences. / Lower fence = Q1−1.5×IQR = 1.75 mm/s. Upper fence = Q3+1.5×IQR = 7.75 mm/s. / Both 9 and 25 exceed 7.75.
Labels: Example (mm/s)
Remember: Here replacing 9 with 25 leaves the quartile ranks and their values unchanged. Both readings cross the upper fence.
Screen: Use the familiar eight columns on 0–26 mm/s axes. Dark outlines at 1.75 and 7.75 bracket a pale allowed zone.
Steps: Draw the middle band at 4–5.5 and pull out a length of 2.25 from each end in opposite directions. [Text 1] > Fix both fence markers on the axis and tag the last column at 9 above the upper fence. [Text 2] > Raise that last column to 25 without moving either cut height, then transfer the same flag to the enlarged top. [Text 3] [Remember]
Data: synthetic: shared readings with 9 and 25 variants, linear quartiles
Why here: The stationary band links quartile robustness to a detection decision on both records.
Talk: The factor 1.5 is a conventional flagging rule. | It does not describe a physical maximum. | The rule is stable here because the last reading does not move the ranks contributing to Q1 and Q3.

## 91. `why-hampel` topic 5, why, 1.25 min (ends at 147)
**Why learn the Hampel filter? It cleaned a wearable oxygen sensor best.**
Text: Researchers tested filters on a wearable skin oxygen sensor. / Hampel worked best in this comparison while preserving the data. / Learn how it uses nearby readings to check a point.
Labels: Skin sensor / Air leak / Schematic
Screen: A wrist with a small sensor patch and its trace below.
Steps: Follow the patch signal to a sharp dip on the trace. [Text 1] > Outline the dip and freeze the surrounding samples while the study result appears. [Text 2] > Slide a window over the dip and highlight neighbours on both sides. [Text 3]
Data: E41: numbers in the text; the drawing is schematic
Why here: A direct comparison in which the method of this section won.
Talk: It is one study with one device. | The two parts of the filter, median and MAD, come next.

## 92. `median-distance` topic 5, definition, 2 min (ends at 149)
**MAD is the median of distances from the median.**
Text: For median absolute deviation (MAD), measure from 4.5 mm/s. / Sort the distances. / MAD = (0.5+0.5)/2 = 0.5 mm/s.
Labels: Example / Absolute distances
Remember: Ignore direction before sorting distances. MAD depends on the middle distances, so one large distance has limited influence.
Screen: Show the same eight columns and a dashed line at 4.5. Below, reserve an ordered distance rail scaled 0–5 mm/s for 0.5 five times, 2.5 twice, 4.5 once.
Steps: Stretch an unsigned tape from the 4.5 line to each top and copy the tape lengths to a lower rail. [Text 1] > Sort the length tags, with the five half-unit tags first, without changing the columns on the upper ruler. [Text 2] > Move a brace to the fourth and fifth sorted distances and return their midpoint tag to the result. [Text 3] [Remember]
Data: synthetic: shared eight readings
Why here: The two distinct middle operations prevent students confusing MAD with the distance from the mean.
Talk: Take absolute distance first, so there are no negative lengths. | Then find the middle of the lengths. | Changing the largest distance can leave the middle lengths fixed.

## 93. `queue-neighbours` topic 5, analogy, 1 min (ends at 150)
**A tall child stands out among children, not among adults.**
Labels: Neighbours / Whole street
Remember: Compare a value with its neighbours. The same value can be normal in one place and strange in another.
Screen: A street with a school class on the left and a group of adults on the right, all in one long row.
Steps: Walk a frame of five people along the row of children. All heights are similar. > The frame reaches one adult between the children. The height bar jumps far above the four neighbours. > The frame continues to the adults. The same height is ordinary there. [Remember]
Data: illustration
Why here: The local comparison is the new idea of the Hampel filter and had no picture.
Talk: The frame is the sliding window. | A single limit for the whole street would have missed this.

## 94. `local-median` topic 5, definition, 3.25 min (ends at 153.25)
**The Hampel filter flags readings far from a local median.**
Text: Include 25 among all eight readings. / Distance = 25−4.5 = 20.5 mm/s. / Scale MAD by 1.4826. Limit = 3×1.4826×0.5 ≈ 2.22 mm/s. / 20.5 exceeds 2.22.
Labels: Example
Remember: The Hampel limit uses nearby spread, so the same departure can be flagged in a quieter window.
Screen: Frame all eight example columns as one window on 0–26 mm/s. The candidate is the last column at 25 and participates in this example window. Show the median at 4.5.
Steps: Frame all eight columns. Draw a black median line at 4.5 and outline 25 in amber. [Text 1] > Extend a vertical tape from 4.5 to 25. Feed both heights into the subtraction and pin 20.5 to the tape. [Text 2] > Copy MAD from the distance rail into the product. Grow a blue bracket upward from 4.5 by 2.22 beside the tape. [Text 3] > Flag the longer amber tape. Leave the reading unchanged. [Text 4] [Remember]
Data: synthetic: eight-value teaching window, 25 variant
Why here: The local bracket shows the three-part rule and allows the next slide to apply it to a sliding window.
Talk: This window ends at 25 and includes it. | The factor 1.4826 puts MAD on a spread scale comparable to SD for normally distributed noise. | The next signal uses a centred window. Flagging still leaves the value intact.

## 95. `why-error-or-event` topic 5, why, 1.25 min (ends at 154.5)
**Why separate errors from events? A tiny odd mark was the first pulsar.**
Text: 1967: Jocelyn Bell saw a strange mark on a telescope chart. / It took up one part in 10 million of the charts. It returned with the same stars. / A deleted outlier can be a discovery.
Labels: Interference / Pulsar / Schematic
Screen: A long paper chart with several marks. A star map above it.
Steps: Unroll the chart. Marks from cars and motors appear at random places, and one small mark stands out. [Text 1] > Unroll the chart of another night. The random marks have moved. The small one sits below the same stars. [Text 2] > Enlarge the small mark. It becomes a row of pulses, one and a third seconds apart. [Text 3]
Data: E42: numbers in the text; the drawing is schematic
Why here: A discovery that a cleaning rule would have deleted.
Talk: She labelled it LGM, for Little Green Men, as a joke. | Repeating at the same place of the sky was the test that separated it from interference.

## 96. `repair` topic 5, before_after, 2.25 min (ends at 156.75)
**The fault log can justify repairing a flagged reading.**
Text: The log confirms a fault at 24 ms. / Replace 3.00 with −0.270 m/s². / Hidden value ≈ −0.584 m/s².
Labels: Simulation / Raw / Working copy / Local median / Fault log
Remember: A fault log can confirm an error without revealing the true value. Label the replacement as an estimate.
Screen: Stack identical 16–32 ms, −1.5 to 3.5 m/s² charts of A indices 8–16. In each, index 12 is 3.0. Put a closed injection log under the lower chart.
Steps: Show both 16–32 ms plots. Start with a nine-sample frame centred at 22 ms, its left edge outside the crop. > Advance the frame one sample to centre on 24 ms. Draw the distance 3.27 beside the local limit 2.92 m/s². > Align the fault log time with the flag. Lower only the copy to the median −0.270. [Text 1] [Text 2] > Reveal the hidden simulation value near −0.584 as a separate hollow marker. Keep the estimate visibly distinct. [Text 3] [Remember]
Data: synthetic: A with index 12 set to 3 and a matching simulated injection log
Why here: The matching log supplies the reason to alter the copy after the statistical rule has supplied a flag.
Talk: The local median replacement is an estimate. | The original masked value is about −0.584 m/s² in the simulation. | A genuine impact deserves to stay if another sensor or the event log confirms it. | Keep the raw observation and record the decision.

## 97. `rule-choice` topic 5, limits, 1.5 min (ends at 158.25)
**Different rules call attention to different readings.**
Text: The 8 mm/s cutoff, IQR and Hampel flag 25 mm/s. / Including 25 keeps its z-score below 3. / The log confirms an impact. Keep 25.
Labels: Example / Rule flags / Context decides
Remember: Several rules can flag the same real event. Check independent evidence before changing the record.
Screen: Use the same eight columns on 0–30 mm/s axes. Place a shortlist of flag symbols below with the 8, 27.8, 7.75 and 6.72 upper boundaries.
Steps: Raise 25 past the fixed-cutoff, IQR and local limits; leave the z-score marker above the column. [Text 1] > Move copies of the three flag symbols into the review tray while the original observation remains at 25. [Text 2] > Reveal a separate matching impact log and let the working copy retain the amber-marked reading. [Text 3] [Remember]
Data: synthetic: shared eight readings, current-window Hampel and illustrative event log
Why here: Seeing agreement among several rules alongside a genuine-event scenario makes the event decision independent of the vote.
Talk: The fixed cutoff models one known boundary. | IQR here uses the full record and Hampel uses a window. | A changing operating state can make yesterday's cutoff unsuitable. | A flagged real event is valuable information.

## 98. `baseline` topic 6, outline, 1 min (ends at 159.25)
**Correct the baseline**
Text: Use a known zero to correct a constant error. / Remove a measured trend when it comes from the sensor. / Keep a real change in the quantity.
Screen: Show the sixth topic card with a kitchen scale and a tilted reference.
Steps: Pull the card's zero mark forward and keep it fixed while the record line moves.
Data: illustration
Why here: The topic starts by asking where a correction comes from.
Talk: One error can be the same on every reading. | Another can grow with time. | A real change can look like either until we check a reference.

## 99. `why-constant-error` topic 6, why, 1.25 min (ends at 160.5)
**Why learn constant baseline errors? A wrong zero put a plane 85 m too low.**
Text: Near Paris in 2022 the pressure setting was 10 hPa too high. / The approach ran parallel to the planned path, about 85 m lower. / Learn to spot a shift even when the slope looks right.
Labels: Correct path / Flown path / 85 m / Schematic
Screen: A sloping approach path to a runway in black and a small aircraft with its own path in amber.
Steps: Turn the pressure setting 10 hPa above the correct mark. [Text 1] > Trace the amber descent below the parallel black path and span the gap with a bracket. [Text 2] > Keep the flown path fixed. Slide a dashed copy up to demonstrate the offset. [Text 3]
Data: E43: numbers in the text; the drawing is schematic
Why here: A pure offset in a real descent: same shape, wrong level.
Talk: The setting was too high. | The aircraft came close to the ground. | The moving copy illustrates the error.

## 100. `tare` topic 6, analogy, 2 min (ends at 162.5)
**An empty scale can already show a reading.**
Labels: Empty pan / Known zero / Added mass
Remember: Zeroing an empty scale removes its offset. The same load still moves the needle by the same amount.
Screen: An analogue kitchen scale with no bowl and a dial marked 0, 20 and 100 g. The needle rests at 20 g. A labelled 80 g weight sits beside it.
Steps: On arrival the scale pan is completely empty, its needle rests at 20 g and the separate 80 g mass sits beside the base. > Show the empty pan and move a pointer from the black zero mark to the amber needle at 20 g. > Place the 80 g weight into the pan and let the needle sweep up to the 100 g tick. > Remove the mass, return the needle to 20 and turn the tare knob to bring it to the black zero. > Replace the same mass and let the needle rise by the same distance to show 80 g. [Remember]
Data: illustration
Why here: The empty pan is a known zero, the needle error is the constant shift and the added mass is the wanted quantity.
Talk: The pan supplies the reference before the mass arrives. | The amount of motion stayed 80 g in this example. | A real sensor can also have a gain error that a single tare will miss.

## 101. `why-baseline-subtraction` topic 6, why, 1.25 min (ends at 163.75)
**Why learn baseline subtraction? A moving ECG line can change a diagnosis.**
Text: Doctors look for small shifts in one part of the ECG, the ST segment. / Even minor baseline changes can alter the heart attack class. / It helps to bring the line back before anyone judges it.
Labels: ST segment / Baseline / Limit / Schematic
Screen: Three heartbeats on a baseline. A limit line lies just above the ST segment.
Steps: Draw three heartbeats on a level baseline. The ST segment stays below the limit line. [Text 1] > The baseline rises slowly with the breath. The ST segment of the third beat crosses the limit although the heart has not changed. [Text 2] > Subtract the baseline. The three beats return to one level and the ST segment falls below the limit. [Text 3]
Data: E45: numbers in the text; the drawing is schematic
Why here: The lecturer's own example: subtraction decides what a doctor sees.
Talk: In the study every tested method was better than leaving the baseline as it was. | The study also shows that each method changes the ST segment a little. | The drawing shows an ideal subtraction. Real methods come close, not to perfection.

## 102. `baseline-level` topic 6, definition, 1.5 min (ends at 165.25)
**The baseline is the level a signal starts from.**
Text: Here the baseline is the sensor reading at rest. / Corrected = reading − baseline. / At rest it reads 2 mm/s. Then 7 − 2 = 5 mm/s.
Labels: Example / At rest / Running
Remember: Baseline subtraction removes the level at rest. Measure that level first, do not guess it.
Screen: A trace on 0–8 mm/s: flat at 2 while the machine rests, then flat at 7 while it runs. A dashed baseline at 2 across the whole width.
Steps: Draw the flat part while the machine rests and extend it as a dashed line across the plot. [Text 1] > Start the machine. The trace rises to 7. A bracket opens from the dashed line to the trace. [Text 2] > Slide the whole trace down until the dashed line lies on zero. The bracket keeps its length and reads 5. [Text 3] [Remember]
Data: synthetic: rest level 2, running level 7 mm/s
Why here: Baseline subtraction is in the lesson plan and the word baseline was never defined.
Talk: Rest means that we know the true speed is zero. | A constant error is the simplest baseline. The next slides treat it. | A baseline can also move slowly. Then we call it drift.

## 103. `constant-offset` topic 6, definition, 1.5 min (ends at 166.75)
**An offset adds the same error to every reading.**
Text: Offset = observed − reference. / Empty pan gives 20−0=20 g. / Corrected load = 100−20=80 g.
Labels: Example / Empty pan / Loaded pan
Remember: Subtract the error measured against a known reference only if that error stays constant across readings.
Screen: Two enlarged dials on a common 0–110 g ruler. Show empty and loaded needle positions and an amber 20 g thickness strip.
Steps: Place the empty needle at 20 and stretch the amber strip back to zero to measure its displacement. [Text 1] [Text 2] > Carry a copy of the same strip to the loaded needle at 100 with its far edge ending at 80. > Send the displacement and the loaded value into the subtraction line, then drop the corrected marker at 80. [Text 3] [Remember]
Data: synthetic: scale example with constant 20 g error
Why here: The matched strip teaches what is measured first and what is subtracted from each observation.
Talk: Separate the known zero from the reading at that zero. | We apply the same difference to all readings only while the error remains constant. | The reading unit remains grams here.

## 104. `why-offset-correction` topic 6, why, 1.25 min (ends at 168)
**Why learn offset correction? Ocean floats check their zero at the surface.**
Text: A float checks its pressure reading against zero at the surface. / For one float type, only about 57% of dive profiles could be corrected. / Learn why saving the zero check matters.
Labels: Surface zero / Raw / Corrected / Schematic
Screen: An ocean cross-section with a float, a surface line and a pressure scale.
Steps: Lift the float to the surface. Copy its nonzero pressure reading to a card. [Text 1] > Subtract that amount from the profile. Align the surface reading with zero. [Text 2] > Remove the card in a second illustration and leave the uncorrected profile flagged. [Text 3]
Data: E48: numbers in the text; the drawing is schematic
Why here: Shows the routine that prevents the accident of the opening.
Talk: The surface supplies the reference. | The percentage counts profiles of one type. | A missing check can limit correction.

## 105. `offset-result` topic 6, before_after, 2 min (ends at 170)
**Subtracting a known offset moves the whole motor trace.**
Text: Zero check gives +0.50 m/s². / Subtract 0.50 m/s² throughout. / At 10 ms, 1.435 becomes 0.935 m/s².
Labels: Simulation / Raw / Corrected / Time (ms) / Acceleration (m/s²)
Remember: Subtracting a constant preserves peak timing and peak-to-trough distance because every sample moves equally.
Screen: Stack 0–40 ms plots on identical −1.5 to 1.6 m/s² axes. Plot A indices 0–20 plus 0.50 above, then subtract 0.50 below.
Steps: Draw the same biased cycle in both panels and place a separate known-zero calibration marker at +0.50. [Text 1] > Slide all lower dots down by the height of the calibration strip with no horizontal movement. [Text 2] > Show the 10 ms pair and move a peak-to-peak bracket between panels without changing its height. [Text 3] [Remember]
Data: synthetic: first cycle of A plus known constant 0.50 m/s²
Why here: Using the same axes shows the preserved wave span and isolates the otherwise confusing vertical translation.
Talk: The reference marker is a separate known-zero calibration observation. | Subtracting this term leaves the simulated motor wave and noise. | If the sensor gain is wrong, subtracting a constant will not repair that larger problem.

## 106. `why-mean-removal` topic 6, why, 1.25 min (ends at 171.25)
**Why remove the mean? The young universe hides in the fourth decimal.**
Text: Two temperatures in the oldest light are 2.7251 K and 2.7249 K. / Subtract their mean of 2.7250 K to get +0.0001 and −0.0001 K. / Learn to reveal small changes beside a large constant.
Labels: Mean / Difference / Schematic
Screen: An oval sky map in one even colour. A tall bar of 2.7250 beside it with a tiny rough top.
Steps: Show the sky map in one flat colour. Two points are measured, and their bars look equal. [Text 1] > Cut the common part of 2.7250 from both bars. Two tiny steps remain, one up and one down. [Text 2] > Stretch the colour scale over the small differences. The flat map turns into a pattern of warm and cold spots. [Text 3]
Data: E46: numbers in the text; the drawing is schematic
Why here: The largest possible example of a useful small change on a large constant.
Talk: Use just these two examples. | The common level is their mean. | The colour scale magnifies the differences.

## 107. `boat-waves` topic 6, analogy, 1 min (ends at 172.25)
**On a boat, you feel the waves and not the depth of the sea.**
Labels: Average level / Wave
Remember: Take away the average level and only the movement around it remains.
Screen: A small boat on a deep sea in cross-section. A ruler reaches from the sea floor to the boat.
Steps: The ruler shows the full depth. The boat moves up and down by a very small part of it. > Draw a line at the average water level and lift the ruler up to it, so that zero lies on this line. > The scale now shows only the wave: a little above and a little below zero. [Remember]
Data: illustration
Why here: Mean removal is a choice of zero, which the tare picture does not show.
Talk: The depth is still there. We only chose a new zero. | Do not do this when the depth is the question.

## 108. `mean-removal` topic 6, definition, 2 min (ends at 174.25)
**Mean removal subtracts the record’s mean from every reading.**
Text: Centred = reading − mean. / 9 − 5 = 4 mm/s.
Labels: Example / Original mean 5 / New mean 0
Remember: Centring preserves fluctuations but loses the original average. Keep that average if the operating level matters.
Screen: Show the shared eight columns on a signed −4 to 10 mm/s ruler with same positions. Retain raw heights faintly and animate outlined centred heights.
Steps: Start with blue columns and the mean at 5. Draw signed arrows from the mean to each top. > Keep the columns faintly visible. Move copies of the arrows down together until their tails meet zero. [Text 1] > Grow outlined bars from zero to the arrow tips, including downward bars for readings below the mean. Attach 4 to the last tip. [Text 2] [Remember]
Data: synthetic: shared eight readings
Why here: The example distinguishes a computed centre from the independently measured correction in the previous slide.
Talk: The mean of the new columns is zero by construction. | A nonzero original mean can be part of what we want to measure. | The room logger next shows a shift that a single fixed mean cannot model.

## 109. `why-drift` topic 6, why, 1.25 min (ends at 175.5)
**Why learn about sensor drift? Ocean robots slowly began to report saltier water.**
Text: Salinity readings from ocean floats drifted. / After 2016 these errors explained about 40% of the gap between measured sea level rise and the sum of known causes. / Learn how drift can resemble a trend.
Labels: True / Drifting sensor / Year / Schematic
Screen: A float in the ocean beside a salinity plot over several years.
Steps: Start two traces together and gradually separate the drifting one. [Text 1] > Draw the gap between measured rise and the sum below. Shade about 40% of the gap. [Text 2] > Trace the shaded portion back to the diverging readings, leaving the remainder grey. [Text 3]
Data: E29: numbers in the text; the drawing is schematic
Why here: Drift that misled climate research shows why a smooth line is not a safe line.
Talk: No single day looked wrong. Only the comparison revealed it. | The remaining misfit had other causes.

## 110. `swing-reference` topic 6, analogy, 2 min (ends at 177.5)
**A swing can keep its motion as its frame rises.**
Text: Relative to the frame, the swing follows the same arc.
Labels: Swing arc / Frame height / Ground reference
Remember: A rising platform changes the seat’s height above ground. A moving baseline can likewise hide steady motion.
Screen: A small playground model on an adjustable platform. The swing seat moves between two identical end positions relative to the frame. Place a fixed post beside the platform.
Steps: On arrival the seat is still and the platform is at its lowest notch beside the black post. No ghost trace or copy is visible. > Rock the seat through two cycles while the platform is level with the first notch on the fixed post. > Raise the platform slowly during the next two cycles so the end points climb but the swing arc stays the same size. > Show a ghost copy of the swing on a platform fixed at the first notch for direct comparison. [Text 1] [Remember]
Data: illustration
Why here: The swing arc is the wanted variation, the rising platform is a changing baseline and the post supplies an independent reference.
Talk: Watch the arc relative to its frame and then relative to the ground. | A moving platform can be something you want to measure in another question. | The instrument example needs evidence about which motion belongs to the sensor.

## 111. `drift` topic 6, definition, 2 min (ends at 179.5)
**Drift is a slow change in measurement error.**
Text: At a fixed reference, error rises from 1 to 3 °C in 20 h. / Average drift rate = (3−1)/20 = 0.10 °C/h.
Labels: Example / Error at reference / Elapsed time
Remember: Two reference checks give an average drift rate. They cannot show whether the error changed steadily.
Screen: Show a fixed reference mark above a small 0–20 h, 0–4 °C error plot. Use a black 0 h reference and an amber error curve.
Steps: Place the two error readings at hours 0 and 20 while the independent reference icon stays visibly fixed. [Text 1] > Draw a horizontal run of 20 h and a vertical rise of 2 °C between the two error readings. > Move the rise and run into the rate expression. Hold a straight line and faint curved path to show possible shapes. [Text 2] [Remember]
Data: synthetic: illustrative constant reference and sensor error
Why here: The rising error at a fixed reference separates drift in a sensor from a room actually getting warmer.
Talk: A straight error rise has a constant rate. | Curved error can have a changing rate. | When the reference changes too, compare with it again before calling the change drift.

## 112. `why-detrending` topic 6, why, 1.25 min (ends at 180.75)
**Why learn detrending? It helps to find planets around other stars.**
Text: A planet passes its star and dims it a little, for a short time. / The star and the telescope change slowly too. This must be removed, but the dip must stay. / It helps to separate slow from short changes.
Labels: Star brightness / Trend / Planet / Schematic
Screen: A star with a small dark planet. Its brightness curve below, sloping and with three tiny dips.
Steps: Move the planet across the star. A tiny dip appears in a curve that also bends slowly. [Text 1] > Lay a smooth trend line along the curve and subtract it. The curve becomes flat and three dips stand at equal distances. [Text 2] > Now follow the curve too closely with the line. The dips vanish together with the trend. [Text 3]
Data: E47: numbers in the text; the drawing is schematic
Why here: Detrending as the step that makes a discovery possible, and that can destroy it.
Talk: The abstract names the difficulty: removing the trend while preserving the planet. | The same balance returns with our room temperature.

## 113. `trend-subtraction` topic 6, definition, 2 min (ends at 182.75)
**Detrending subtracts an estimated trend from each reading.**
Text: Assume linear drift: 1 °C at the start, 0.10 °C more each hour. / Error at 16 h = 1+0.10×16 = 2.60 °C. / Corrected temperature = 27.97−2.60 = 25.37 °C.
Labels: Simulation / Reading at 16 h / Estimated error
Remember: A steady drift rate requires a different correction at each time because the error accumulates.
Screen: Show an amber trend strip changing from 1 to 2.60 °C over 0–16 h and a separate tall raw-reading bar for 27.97 °C at 16 h.
Steps: Show the 1 °C starting error and the previous 0.10 °C per hour slope beside the raw bar. [Text 1] > Advance the cursor to 16 h. Grow the error strip from 1 to 2.60 and carry the factors into the product. [Text 2] > Cut that length from a copy of 27.97. Place 25.37 on the remaining bar. [Text 3] [Remember]
Data: synthetic: B logger with bias 1+0.10t °C
Why here: The changing height of the cut reinforces that different times can receive different corrections.
Talk: The trend is a model indexed by time. | A fit to independent reference errors is safer when the wanted signal also moves slowly. | Now apply the estimated error to many times.

## 114. `detrend` topic 6, before_after, 2.25 min (ends at 185)
**Removing sensor drift can keep the daily temperature cycle.**
Text: Use checks at 0 and 20 h. / Estimated error = 1+0.10t °C for t hours. / At 16 h, 27.97 becomes 25.37 °C. / The independent check agrees.
Labels: Simulation / Raw logger / Corrected / Reference checks
Remember: Test a drift correction against a reference reading left out of the calculation.
Screen: Stack matched 0–24 h, 20–31 °C room charts. Use an amber logger line, a green corrected line and black reference checks at 0 and 20 h. The check at 16 h stays hidden until the last step.
Steps: Show the raw trace and its untouched copy. Reveal only the 0 and 20 h reference checks. [Text 1] > Measure errors 1 and 3 °C. Join those errors on a separate strip and mark the predicted 2.60 at 16 h. [Text 2] > Subtract the changing error from the lower trace and mark 25.37 at 16 h. [Text 3] > Uncover the independent 16 h reference cross at the corrected point, together with the last sentence. Keep the daily arc visible. [Text 4] [Remember]
Data: synthetic: B and B + 1 + 0.10t; reference checks use B at 0, 16, 20 h
Why here: The room case shows subtraction of the error model without losing daily warming and cooling.
Talk: The simulated reference checks know the imposed error. | In a real room the checks have uncertainty and only sample a few times. | If we remove a trend directly from the observed temperature, we could remove part of a real daily cycle.

## 115. `why-drift-shape` topic 6, why, 1.25 min (ends at 186.25)
**Why learn linear and nonlinear drift? A satellite’s error had the shape of a U.**
Text: Tide gauges revealed an error in TOPEX satellite measurements of sea level. / The error followed a U shape. A straight line missed the bend. / Learn why drift shape affects estimates of how fast sea level rise accelerates.
Labels: Satellite error / Straight line / Year / Schematic
Screen: A satellite above the sea, a tide gauge at the coast and an error plot over some years.
Steps: Add each satellite minus gauge difference to the time plot. [Text 1] > Lay a straight line across the U and draw vertical gaps at the ends and centre. [Text 2] > Bend a dashed candidate curve towards the U. Leave the measured dots and remaining gaps visible. [Text 3]
Data: E44: numbers in the text; the drawing is schematic
Why here: The shape of a drift had consequences for a much discussed number.
Talk: The study shows that the correction affects the estimated acceleration of sea level rise. | Only the independent tide gauges made the shape visible.

## 116. `curvature` topic 6, limits, 2.75 min (ends at 189)
**Nonlinear drift curves, so a straight correction misses it.**
Text: At 10 h the line gives 2 °C of error. The check gives 1 °C. / Subtracting 2 °C leaves the result 1 °C too low.
Labels: Example / Reference checks / Straight estimate / Curved model / Logger / Reference
Remember: Remove only the sensor error. Warming also measured by an independent reference may be real.
Screen: Upper plot of reference error, 0–20 h and 0–4 °C. Black checks at (0,0), (10,1), (20,4). Below, two aligned schematic rulers show logger and reference heights.
Steps: Stretch an orange line between the endpoint checks. Keep the middle check covered and lower rulers dim. > Move a probe along the line to 10 h. Slide its orange 2 °C strip against the exposed black 1 °C check and outline the excess. [Text 1] > On the lower logger ruler start 1 °C above a black reference tick. Pull down by the orange 2 °C strip. Mark the 1 °C shortfall and trace a possible dashed curve through all checks above. [Text 2] > Restore the excess degree. Raise the reference and corrected logger together by equal amounts. Leave both aligned with the upper discrepancy visible. [Remember]
Data: synthetic: illustrative sensor error 0.01t²; separate schematic real warming
Why here: The intermediate check tests the assumed straight model and the room sketch shows when trend removal would remove something real.
Talk: A line through two points cannot check its own shape between them. | A curve through three points illustrates a model, with more checks needed to judge it. | When the reference warms too and follows the record, keep that change. | Next we change units and scales without mistaking the change for calibration.

## 117. `scaling` topic 7, outline, 1 min (ends at 190)
**Scale and split**
Text: Convert units to communicate a physical quantity. / Choose a scale for the comparison you need. / Mark where the operating state changes.
Screen: Show the seventh road-map card with two rulers and a divider.
Steps: Move the rulers and divider into the foreground in the order they will be taught.
Data: illustration
Why here: The two rulers and the divider give students two distinct decisions to make about an unchanged record.
Talk: Units can change while the physical quantity stays the same. | A display or model may use a different scale. | If the equipment changes state, one comparison can mix two very different kinds of motion.

## 118. `rulers` topic 7, analogy, 1.5 min (ends at 191.5)
**The same toys can be measured with different rulers.**
Labels: Two rulers / Stretch mat / Movable zero
Remember: Changing a ruler changes the number beside a toy. Choosing a new zero also changes what that number measures.
Screen: Line up eight toys with heights proportional to the familiar eight columns. Use a centimetre ruler, a millimetre ruler and an elastic strip with moveable reference pins.
Steps: Place the eight toys beside two rigid rulers and an upright elastic strip pinned at zero. > Swap centimetres for millimetres beside one stationary toy. > Copy all toy heights onto the strip before stretching it vertically. Leave the toys still. > Release the strip. Pin the shortest and tallest marks, then mark the shared level as an alternative zero. [Remember]
Data: illustration
Why here: The rigid rulers represent unit conversion, the elastic mat represents multiplication, and the pins represent chosen anchors for comparing sizes.
Talk: Changing units leaves the physical toy unchanged. | On the stretch mat the numerical representation is changed by a factor. | Real readings can be signed and may later fall beyond the reference pins.

## 119. `orbiter-units` topic 7, why, 1.25 min (ends at 192.75)
**Why learn unit conversion? A forgotten one cost a Mars orbiter.**
Text: Mars Climate Orbiter, 1999. A file used pound-force seconds instead of newton seconds. / 1 pound-force second ≈ 4.45 newton seconds. / The software underestimated the push. Report: units. Missing: unit conversion (4.6).
Labels: Planned path / Actual path / Schematic
Screen: Two bars for the same push: a short bar labelled 1, a long bar labelled 4.45. Below, Mars with a planned blue path and a lower amber path, about 170 km apart, not to scale.
Steps: Show one push of the thruster. Two cards describe it, with different numbers. [Text 1] > Stretch the short bar beside the long one until 4.45 short lengths fill it. [Text 2] > Let the small errors add up along the way to Mars. The amber path arrives below the blue one. [Text 3]
Data: E16: factor 4.45 and about 170 km; bars and paths schematic
Why here: A documented loss caused by the simplest step of this topic. Moved before the definition, so it is the reason to learn it.
Talk: Both cards describe the same firing. | The unit mismatch was the root cause among several contributing factors. | The spacecraft arrived about 170 km lower than planned and was lost.

## 120. `unit-change` topic 7, definition, 1.5 min (ends at 194.25)
**Unit conversion expresses the same quantity in another unit.**
Text: 1 m = 1000 mm. / 5 mm/s ÷ 1000 = 0.005 m/s.
Labels: Example / Same speed
Remember: A larger unit needs a smaller number for the same speed. Always report the new unit with the value.
Screen: Place one marker across two aligned rulers, 0–10 mm/s above and 0–0.010 m/s below. Use blue columns at the eight shared speeds.
Steps: Reveal the position at 5 on the top ruler and lock the common marker so it cannot move. [Text 1] > Translate the bottom ruler into place so the same point now aligns with its 0.005 label. [Text 2] > Carry the 1000 factor into the worked line and leave both equivalent labels beside the same marker. [Remember]
Data: synthetic: one value from the shared eight readings
Why here: A stationary marker demonstrates that changing the unit changes the number while preserving the measured speed.
Talk: The denominator seconds stays the same. | Converting millimetres to metres shrinks the numerical value. | Only use the physical conversion factor for a unit conversion.

## 121. `why-amplitude-scaling` topic 7, why, 1.25 min (ends at 195.5)
**Why learn amplitude scaling? Satellite images arrive as plain whole numbers.**
Text: Landsat stores reflectance as whole numbers. / Example pixel 18,000 × 0.0000275 = 0.495. Subtract 0.2 to get 0.295. / Learn how a scale factor changes a stored value.
Labels: Stored number / Reflectance / Schematic
Screen: A satellite above a field. One pixel of its image is enlarged and carries the number 18 000.
Steps: Zoom from the satellite image into the 18,000 pixel card. [Text 1] > Pass it through the multiplier and pause at 0.495. Slide it through the offset gate to 0.295. [Text 2] > Highlight the multiplier alone and send the remaining row through both gates. [Text 3]
Data: E51: numbers in the text; the drawing is schematic
Why here: Scaling as a step that every user of real sensor files meets.
Talk: 0.295 means that the field reflects about 30% of the light. | The factor stands in the documentation. Without it the data are useless.

## 122. `amplitude-gain` topic 7, definition, 1.5 min (ends at 197)
**Amplitude scaling multiplies all values by a chosen factor.**
Text: Scaled value = gain × reading. / With gain 2, 2 × 5 mm/s = 10 mm/s.
Labels: Example / Gain 2 / Same sample positions
Remember: Here a unitless gain doubles the amplitudes in the copy. Times and units stay the same.
Screen: Keep the eight teaching columns on a 0–20 mm/s axis. Light blue outlines hold the original values; dark blue fills show the gain-applied values.
Steps: Show original and scaled column tops overlapping at gain one while the position numbers stay fixed. [Text 1] > Move the gain marker to 2 and lift the blue fill of the 5 column to ten beside its old outline. [Text 2] > Lift the other seven blue fills to twice their original heights without changing their order on the horizontal axis. [Remember]
Data: synthetic: shared eight readings with a numerical gain of two
Why here: A single moving gain makes clear how one multiplier changes amplitude and preserves time positions.
Talk: Here the factor changes the values in the same unit. | A known calibration factor can be useful if the sensor conversion requires it. | A display gain alone cannot measure a missing peak.

## 123. `why-min-max` topic 7, why, 1.25 min (ends at 198.25)
**Why learn min-max scaling? Your air quality app uses the same formula.**
Text: Ozone and dust concentrations use different units. / The US air quality index scales each reading between two nearby limits within one colour band. / Learn to place each value between its limits.
Labels: Ozone / Dust / Index / Schematic
Screen: Two rulers with different units and one index scale with coloured zones between them.
Steps: Pin an ozone and a dust reading on separate rulers beside the coloured index. [Text 1] > Bracket the two limits surrounding the ozone reading. Stretch only that interval onto its matching index band. [Text 2] > Repeat for dust. Project both markers onto the index and keep the other bands fixed. [Text 3]
Data: E49: numbers in the text; the drawing is schematic
Why here: Students see the result of this formula on their phones.
Talk: The index does this in pieces, one for each colour zone. | The limits come from health rules, not from the data of the day. We will need this point later.

## 124. `range-map` topic 7, definition, 2 min (ends at 200.25)
**Min-max normalisation maps the reference extremes to zero and one.**
Text: Scaled = (reading−minimum)/(maximum−minimum). / For 5 mm/s, (5−2)/(9−2) ≈ 0.43.
Labels: Example / Original (mm/s) / New values (unitless)
Remember: A normalised value gives the fraction of the reference range above the minimum. Equal limits make division impossible.
Screen: Use the shared eight columns and two aligned vertical rulers, one at 0–10 mm/s and one at 0–1. Paint the 2 and 9 anchors black.
Steps: Slide a pair of brackets in towards the shortest and tallest blue columns to identify 2 and 9. > Clone the columns onto the second ruler and shift their baseline by subtracting two from each height. [Text 1] > Shrink the resulting span of seven to one and attach the 0.43 callout to the two original 5 columns. [Text 2] [Remember]
Data: synthetic: shared eight readings
Why here: The shift and stretch show why the minimum is subtracted from both the reading and the top of the reference span.
Talk: The endpoints come from a chosen reference set. | The new values are unitless. | If all reference readings are equal, the denominator is zero and this expression is undefined.

## 125. `normalised-motor` topic 7, before_after, 2 min (ends at 202.25)
**The motor cycles keep their timing on the new scale.**
Text: Set limits using all 101 samples. / At 10 ms, 0.935 m/s² becomes 0.950. / Zero acceleration maps to 0.508.
Labels: Simulation / Time (ms) / Original (m/s²) / Scaled (unitless)
Remember: After min-max scaling, zero represents the reference minimum. It need not mean zero acceleration.
Screen: Stack the first motor cycle over a scaled copy on the same 0–40 ms time axis. Use −1.2 to 1.2 m/s² above and 0–1 below. Fit extrema over all 101 A samples.
Steps: Show the original first-cycle dots and reveal reference minima and maxima from the full record as fixed dashed rules. [Text 1] > Copy each dot to the lower chart using the fixed 101-sample scale and anchor the two reference rules at 0 and 1. > Sweep a vertical guide through 10 ms to show the paired values and carry the original zero rule down to 0.508. [Text 2] [Text 3] [Remember]
Data: synthetic: A with min-max parameters fit over its 101 samples
Why here: The paired timings show what the scale preserves and the displaced zero shows what the numerical zero now means.
Talk: The reference extrema were estimated from the full simulation record. | The original physical zero is generally somewhere inside the new interval. | A new peak can alter fit parameters if we estimate them again.

## 126. `why-standardise` topic 7, why, 1.25 min (ends at 203.5)
**Why learn standardisation? It compares drought in a desert and a rainforest.**
Text: The same 100 mm of rain can be unusual in different ways. / The drought index transforms rainfall before comparing regions. Our example uses a simpler z-score. / Learn to compare each reading with its local climate.
Labels: Desert / Rainforest / z / Schematic
Screen: Two rain gauges with very different normal levels. One common z-axis below.
Steps: Pour the same amount of rain into both gauges. It overflows the desert mark and hardly reaches the rainforest mark. [Text 1] > Turn each gauge into a distance from its own mean, measured in its own SD. [Text 2] > Place both on the z-axis. The desert stands far on the wet side and the rainforest on the dry side. [Text 3]
Data: E50: numbers in the text; the drawing is schematic
Why here: The same formula as in topic 5, with a different purpose: comparison instead of flagging.
Talk: The real index first adjusts the shape of the rainfall data. | The 100 mm are our example. The idea is from the index.

## 127. `standardise` topic 7, definition, 2 min (ends at 205.5)
**Standardisation puts every reading on a z-score scale.**
Text: Standardised value = (reading−mean)/SD. / (9−5)/2 = 2 means two SDs above the mean.
Labels: Example / Original (mm/s) / New values (unitless)
Remember: Standardising by a nonzero SD gives the reference data mean zero and SD one. Later data may differ.
Screen: Reuse the same eight teaching columns above a transformed copy. Mark original mean 5 with a dashed line and one SD ruler segment as 2 mm/s.
Steps: At arrival show the eight columns and lower a small scale marked in SD units beside them. > Slide copied columns down by five so the mean sits at zero, holding their horizontal positions. [Text 1] > Compress the copied vertical distances by two and put the new tag +2 at the top of the last copied column. [Text 2] [Remember]
Data: synthetic: shared eight readings and nonzero population SD
Why here: Connecting the earlier individual score to a transformed record avoids teaching the same operation as a new formula.
Talk: This applies the z-score formula to every reading. | Mean zero and SD one refer to the data used to set the parameters. | If SD is zero the expression is undefined.

## 128. `new-peak` topic 7, limits, 2 min (ends at 207.5)
**A new peak can change values you already scaled.**
Text: Replace 9 with 25. / Using new limits moves 5 from 3/7 ≈ 0.43 to 3/23 ≈ 0.13. / Original limits keep 0.43. Now 25 maps to 23/7 ≈ 3.29.
Labels: Example / Refit anchors / Fixed anchors
Remember: Fixed limits preserve earlier comparisons. Later readings can fall outside the original scaled range.
Screen: Show the same eight raw columns on 0–26 mm/s and two small output rulers on common 0–3.5 axes. One uses refit anchors, one preserves original anchors.
Steps: Pin blue copies of 5 at 0.43 on both lower rulers. Mark 1 on each. > Raise the last raw column to 25. Highlight the unchanged distance from 2 to 5. [Text 1] > Extend only the first reference span to 23. Move its blue markers down to 0.13 as the denominator changes. [Text 2] > Keep the second blue markers at 0.43. Carry an amber copy of 25 up to 3.29 on that ruler and retain the line at 1. [Text 3] [Remember]
Data: synthetic: shared readings and the 25 variant, compared using two reference choices
Why here: Different handling of later data makes the choice of scale operational and exposes a false expectation of guaranteed 0–1 values.
Talk: Use physical units for physical limits, a fixed interval for a display contract, or SD units when the centre and spread are meaningful. | Large extremes can move both types of fitted scale. | In an AI workflow fit on training data, then apply those parameters to later data. | A result above one says the reference range was exceeded.

## 129. `why-choose-scaling` topic 7, why, 1.25 min (ends at 208.75)
**Why choose a scaling method? A poor choice can hurt classification.**
Text: Researchers compared scaling methods for AI classifiers. / Best and worst often differed clearly. A poor choice could be worse than no scaling. / The choice is part of the result.
Labels: No scaling / Poor choice / Other method / Schematic
Screen: Three identical data cards in front of three gates and an empty score panel. No numbers on the bars.
Steps: Route identical cards through the three gates. [Text 1] > Grow the unscaled bar first. Stop a poor choice below it and leave the third result open. [Text 2] > Extend the unscaled height as a dashed guide and bracket the loss. [Text 3]
Data: E52: numbers in the text; the drawing is schematic
Why here: Turns the list of methods into a decision with consequences.
Talk: The bars show an order only. The paper has the numbers for each data set. | So we need questions for choosing. The next slide gives them.

## 130. `choose-scale` topic 7, method, 1.5 min (ends at 210.25)
**The question decides which scaling method fits.**
Text: Physical meaning: convert units. / Known limits: min-max. / Different units or spreads: z-score. / Stronger or weaker signal: amplitude scaling.
Labels: Example / Question / Method
Remember: Use min-max with trusted limits. One extreme stretches a fitted range and also shifts mean and SD.
Screen: Four question cards at the left, four rulers at the right: units, zero to one, SD steps, gain. The eight shared columns stand in the middle.
Steps: Take the first card, 'What is it in m/s?'. The columns keep their height and only the ruler changes. [Text 1] > Take 'Where between the limits?'. The ruler from 0 to 1 snaps to the two limits. [Text 2] > Take 'How unusual, compared with another sensor?'. The ruler counts SD steps from the mean. [Text 3] > Take 'Make it larger'. All columns grow by the same factor. Leave each card beside its ruler. [Text 4] [Remember]
Data: synthetic: the shared eight readings
Why here: Selecting a suitable method is a lesson-plan item and had no slide.
Talk: There is no best method, only a question that it answers. | For AI, take the limits or mean and SD from the training data and keep them for later data. | Write the chosen method and its numbers beside the data.

## 131. `why-changepoint` topic 7, why, 1.25 min (ends at 211.5)
**Why learn to find a changepoint? Moving a thermometer can look like climate change.**
Text: Moving a weather station can cause a sudden jump in its record. / NOAA compares nearby stations to find shifts unrelated to climate. / Learn where to split a record before averaging.
Labels: Station / Neighbour / Move / Schematic
Screen: A weather station beside a building and a neighbouring station in a field. Two temperature lines below.
Steps: Move one station and step its line down while the neighbour continues. [Text 1] > Subtract the neighbour. Reduce shared motion while keeping the step and small variations. [Text 2] > For the classroom example place a divider at the jump and draw separate means. [Text 3]
Data: E53: numbers in the text; the drawing is schematic
Why here: A national agency needs this step before it can say anything about a trend.
Talk: A move can imitate a climate change. | NOAA compares stations and adjusts shifts. | Here we practise locating the split.

## 132. `changepoint-analogy` topic 7, analogy, 1.5 min (ends at 213)
**A washing machine shakes differently when the spin starts.**
Labels: Still drum / Start marker / Spinning drum
Remember: Repeated shaking after the spin starts signals a new operating state. One brief shake would be weaker evidence.
Screen: One drum with one hanging tag above six empty snapshot frames. Mark the switch between frames three and four.
Steps: The drum and tag are still. All six frames are empty. > Save three successive views of the vertical tag in the first three frames. > Start the drum. Swing the tag and save three successive tilted positions in the remaining frames. > Slide the divider between the still and moving groups. Preserve all snapshots. [Remember]
Data: illustration
Why here: The spin switch represents a change in operating state and the tag motion stands for spread before and after it.
Talk: The start is visible because the animation supplies a switch marking. | A record may only supply evidence of the change. | One brief bump need not be a lasting change.

## 133. `state-boundary` topic 7, definition, 2 min (ends at 215)
**A changepoint marks a lasting shift in signal behaviour.**
Text: The motor switches on at 200 ms. / Calculate SD separately on each side. It rises from 0.039 to 0.709 m/s².
Labels: Simulation / Motor off / Motor running
Remember: A sustained change in spread can mark a changepoint even if the centre stays steady.
Screen: Two schematic rectangles display spread while sharing a time ruler 0–400 ms. The division at 200 ms is a black solid line.
Steps: Keep the time rail continuous. Span the off section with a blue band and attach the small SD bracket. > Advance the cursor across the known switch. Expand an amber band around the same centre over the running section. [Text 1] > Pin the divider at 200 ms. Attach each SD to its full section and leave both bands touching at the divider. [Text 2] [Remember]
Data: synthetic: off and running sections from the existing A-based switch simulation
Why here: The example establishes that a sustained change in spread can define a boundary even when the level barely shifts.
Talk: A changepoint can mark a change of level or variability. | Here the switching time is known. | In a real series a changepoint estimate has uncertainty and needs context.

## 134. `motor-changepoint` topic 7, before_after, 2.75 min (ends at 217.75)
**Splitting the motor record keeps its two states visible.**
Text: Combined SD = 0.503 m/s². / Split at 200 ms. / Off SD = 0.039 m/s². Running SD = 0.709 m/s².
Labels: Simulation / Time (ms) / Acceleration (m/s²) / Known switch
Remember: Pooling quiet and active periods can overstate vibration during rest and understate it during operation.
Screen: Two aligned 0–400 ms plots, −1.2 to 1.2 m/s². Plot the first 100 noise samples then 101 A observations. Use blue before 200 ms and amber from 200 ms.
Steps: Trace the full upper record left to right. Grow a grey band one SD high from the combined mean and label its height 0.503. [Text 1] > Drop a copy of the trace and band onto the lower axes. Cut only the lower band at the black 200 ms switch line. [Text 2] > Move each half to its own mean. Shrink the blue height to 0.039 and grow the amber height to 0.709, updating both labels with the brackets. [Text 3] > Send the upper band outline down over the split bands. Hold its excess over blue and its shortfall over amber as dashed outlines. Keep both records intact. [Remember]
Data: synthetic: existing A-based switch simulation, 201 samples
Why here: The comparison shows why one scale calibrated over several operating states can give misleading context.
Talk: The combined spread is a statistic for this mixture of states. | Whether to scale sections separately depends on what differences the analysis should retain. | We stopped at a known split. Part 5 develops windows for features. | Next we choose decisions for four realistic contexts.

## 135. `applications` topic 8, outline, 1 min (ends at 218.75)
**Applications**
Text: Use a reference where one exists. / Validate estimates with held-back data. / Send unresolved signals for review.
Screen: Show the final route card with an air sensor, a lander, a wristband and a solar panel. Place a separate open review tray underneath.
Steps: Pull the four small objects into the reading area and hold the review tray open.
Data: illustration
Why here: The four cases transfer one decision sequence across different systems.
Talk: Each case has a purpose, a raw record and a decision. | Look for what provides an independent check. | We will finish with the point from the cover.

## 136. `why-iot-cleaning` topic 8, why, 1.25 min (ends at 220)
**Why clean IoT data? Some home weather stations measure the living room.**
Text: Private weather stations can help map city temperatures. / Some sensors sit indoors or in sunlight. Berlin retained about 82% of readings after the main checks. / Learn to check exposure before combining readings.
Labels: Outdoors / Indoors / In the sun / Schematic
Screen: A city map with many small house icons, each with a thermometer.
Steps: Light house thermometers on the city map. Send reading marks to a separate strip. [Text 1] > Zoom into an indoor sensor and a sunlit one. Highlight about 82 of 100 reading marks after checks. [Text 2] > Return to the map with every house in place. Keep the retained strip visible. [Text 3]
Data: E54: numbers in the text; the drawing is schematic
Why here: The problem with IoT networks is placement and care, not electronics.
Talk: The percentage counts observations. | Placement is one potential problem. | The study describes several checks.

## 137. `air-sensor-case` topic 8, apply, 1.5 min (ends at 221.5)
**One published equation corrects a low-cost air sensor.**
Text: PM2.5 = 0.524 × raw − 0.0862 × humidity + 5.75. / Raw 40 µg/m³ at 50% humidity: 20.96 − 4.31 + 5.75 = 22.4 µg/m³. / Paper: bias. Steps: 4.5, 4.6.
Labels: PurpleAir / Raw = PAcf_1 / Humidity (%) / Corrected
Remember: A correction can combine gain and offset. It fits only its own sensor type.
Screen: A PM2.5 ruler from 0 to 50 µg/m³ with an amber raw bar at 40. Three gates: gain, humidity, offset. An empty slot for the corrected bar.
Steps: Show the raw bar at 40 and the three gates with their numbers. [Text 1] > Pass the bar through the gates: it shrinks to 20.96, drops by 4.31 and rises by 5.75. It stops at 22.4. [Text 2] > Stand the green bar beside the amber one. Under each gate its topic card lights up. [Text 3] [Remember]
Data: E11 equation 10; input values are an example
Why here: A real environmental network that students can recalculate.
Talk: This is the equation behind the smoke map of the opening. | The equation is from the paper. The input of 40 and 50% is our example. | It was fitted against reference monitors in 16 US states.

## 138. `why-robot-sensors` topic 8, why, 1.25 min (ends at 222.75)
**Why correct robot sensors? A Mars rover’s wheels can turn without moving it.**
Text: The rover counts wheel turns to know its position. / On sand and slopes the wheels slip. Camera images corrected the estimate. / A robot acts on what it measures.
Labels: Wheel count / Camera estimate / Schematic
Screen: A rover on a sandy slope. A ruler along the slope with two markers.
Steps: Turn the wheels on sand and advance the wheel marker while the rover barely moves. [Text 1] > Align a rock in successive camera views. Move the camera estimate a shorter distance along the ruler. [Text 2] > Bring the wheel estimate back towards the camera estimate and leave the original outlined. [Text 3]
Data: E55: numbers in the text; the drawing is schematic
Why here: An error that comes from the surroundings and not from the sensor itself.
Talk: The slip detected went up to 125%, which means the rover even slid backwards. | The wheel sensor was not broken. Its assumption was.

## 139. `mars-lander-case` topic 8, apply, 1.5 min (ends at 224.25)
**A clipped rotation reading led to a height estimate below ground.**
Text: Schiaparelli, 2016: it turned faster than its sensor could measure. / The calculated height fell below ground, the parachute left early and the lander crashed. / Inquiry: saturation (4.2).
Labels: Sensor limit / Calculated height / Real height / Schematic
Remember: A capped reading spreads its error into later calculations. Flag it first.
Screen: Upper strip: rotation rate against time with a limit line. Lower strip: a height ruler with ground at zero, a blue marker for the real height and an amber marker for the calculated height.
Steps: Raise the rate to the limit and hold the flat section for about one second. [Text 1] > Trace the clipped input to the height calculation. Lower the amber estimate below ground and release the parachute while the blue marker stays high. [Text 2] > Replay in a separate teaching panel. Flag the capped segment and pause the calculation for review. [Text 3] [Remember]
Data: E15; both strips schematic, no recorded values
Why here: A robotic system lost through a problem from topic 3.
Talk: In reality the lander was still about 3.7 km high. | ESA says the saturation caused a large error in the estimated attitude, the direction the lander was pointing. | The inquiry lists more weaknesses. Saturation was the start of the chain.

## 140. `why-wearable-ai` topic 8, why, 1.25 min (ends at 225.5)
**Why prepare wearable data for AI? The error grows when you move.**
Text: Researchers compared wrist heart rate readings at rest and during activity. / Average error was 30% higher during activity. / Learn to check whether movement could mislead an AI model.
Labels: Rest / Activity / Error / Schematic
Screen: A wrist with an optical sensor and two error bars without numbers on the axis.
Steps: The arm rests. Light enters the skin and returns with a clean pulse. A first error bar appears. [Text 1] > The arm swings and the device shifts on the skin. The pulse is mixed with the swing, and the second bar is 30% taller. [Text 2] > Both traces travel to an AI box. A question mark sits on the mixed one. [Text 3]
Data: E56: numbers in the text; the drawing is schematic
Why here: The data for an AI are worst exactly when the wearer does something interesting.
Talk: That an AI may learn the movement is our warning. The study measured the error only. | This is the kind of data that students will use in projects.

## 141. `wearable-missing-case` topic 8, apply, 1.5 min (ends at 227)
**A wearable can keep working when one sensor goes silent.**
Text: One sensor was missing. Researchers estimated its input. / In seven health tasks, accuracy stayed within 5% of the complete data. / Paper: missing sensor data (4.2, 4.3). Step: filling.
Labels: Sensor absent / Estimated input / Schematic
Remember: Good accuracy of the whole system does not prove that each estimated value is right.
Screen: Two sensor lanes at the left lead into a classifier tile. Its result window is at the right. The lower lane has a plug.
Steps: Pass both cards into the classifier and mark the complete-data accuracy. > Disconnect one sensor and slide a dashed estimate into its slot. [Text 1] > Draw a band within 5% of the complete-data result. Place the comparison inside the band without specifying a gap. [Text 2] > Highlight the gap and filling cards while keeping the estimate dashed. [Text 3] [Remember]
Data: E1; schematic lanes
Why here: Documented use of filling before an AI model.
Talk: The estimate is an input for the model, not a recovered measurement. | The authors chose the estimate with the classifier in mind. | The study covers one missing sensor at a time.

## 142. `why-monitoring` topic 8, why, 1.25 min (ends at 228.25)
**Why make monitoring reliable? A broken power supply triggered earthquake alerts.**
Text: Japan, 1 August 2016. A station power supply failed. / Sudden data jumps triggered earthquake forecasts. The agency stopped using 15 similar stations temporarily. / Learn how a sensor fault can trigger an automatic response.
Labels: Station / Alert / Ground / Schematic
Screen: A seismometer on calm ground, a small power unit beside it and an alert tower.
Steps: Keep the ground still. Flicker the power unit and jump the trace. [Text 1] > Light the forecast tower and disconnect 15 station symbols from its input line. [Text 2] > Trace the jump back to the power unit and hold the inactive inputs grey. [Text 3]
Data: E57: numbers in the text; the drawing is schematic
Why here: Closes the lecture with a system that acted alone on one faulty signal.
Talk: The notice describes a power supply failure. | Its underlying cause was uncertain. | Stopping use of stations also reduces coverage.

## 143. `solar-loss` topic 8, limits, 1 min (ends at 229.25)
**Removing too many readings can leave a misleading record.**
Text: Solar monitoring guidance warns against excessive removal. / Few usable readings remain near midday.
Labels: Observation strip / Retained readings / Missing hours / Schematic
Remember: Missing hours can bias a daily summary when the remaining readings cover only certain parts of the day.
Screen: Two aligned rails of 24 hourly slots. Upper rail uses solid blue observations, amber crosses for invalid entries and hollow gaps clustered near midday as in the schematic. Lower rail starts empty.
Steps: Walk a cursor along the upper rail, leaving amber crosses and hollow gaps at their original times. [Text 1] > Lower solid blue cards vertically into matching hours only. Stop the cursor over the central gap and extend a shaded bracket across the empty run. [Text 2] > Sweep the cursor along the lower rail. Light the matching upper card at each retained hour and keep the bracket lit while no card answers. Leave both rails aligned. [Remember]
Data: E7; schematic example
Why here: A strip of apparently good survivors can give a distorted impression of coverage, which sets up a reason to send records for review.
Talk: The guidance applies when raw quality is poor to start with. | The strip shows an illustrative pattern of loss. | Report coverage along with values that remain.

## 144. `monitor-design` topic 8, innovate, 2 min (ends at 231.25)
**Doubtful monitoring data can wait for a human decision.**
Text: Save raw readings. / Send the flagged time, neighbours and independent log for review. / Record the old value, replacement and reason.
Labels: Raw record / Rules / Working copy / Review tray / Illustration
Remember: Keep the raw record and document each edit so a reviewer can trace or reverse the change.
Screen: Four vertical stations connected by arrows. Use an intact blue record strip, a rule station issuing amber flags, a green working copy and a tray with the source time span and event log.
Steps: Route the blue strip into a read-only raw slot and send a tagged copy through the rule station. [Text 1] > Branch unclear flags into the tray along with the time span and independent log, keeping source tags attached. [Text 2] > Send a verified edit to the working copy with its old and new values visible, then leave the doubtful case pending review. [Text 3] [Remember]
Data: illustration
Why here: The design turns the lecture's scientific judgement into a system that a person can inspect.
Talk: Use separate fields for measured, estimated and flagged status. | Give review enough context to distinguish a genuine event from a sensor fault. | A monitored process can make a different decision after a new reference or fault report arrives.

## 145. `handover` topic 0, close, 1.25 min (ends at 232.5)
**A confirmed impact belongs in the record.**
Text: Keep the peak. Keep the reason.
Labels: Confirmed impact / Review complete
Screen: Bring the exact cover composition back with the eraser stopped above the same amber peak. Behind the trace is a small machine status box.
Steps: Slide a timestamped impact report beside the amber point so its time aligns with the point's vertical guide. > Move the eraser away from the trace and stamp the review card, leaving the amber point at its original height. [Text 1]
Data: illustration; same schematic trace as cover
Why here: Making a concrete decision resolves the opening question and ties preservation to independent corroboration.
Talk: Here the separate record confirms the impact at the same time. | We keep this peak and record the review outcome. | If the evidence were inconclusive, the peak would remain flagged for review.
