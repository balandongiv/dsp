# Frequency-Domain Signal Analysis

Topic 1: See what repeats. Take-home: A signal can be described as readings over time or as the repeating components that add together.
Topic 2: Find the repeating parts. Take-home: The DFT matches a finite record against test waves. The FFT computes that same result with less work.
Topic 3: Read the lines. Take-home: Read the horizontal rate first. Line size, angle, power and density have different meanings and units.
Topic 4: Choose what to record. Take-home: Sampling rate sets range. Duration sets basic spacing. More transform points cannot replace more measured data.
Topic 5: Soften the record edges. Take-home: Tapering can reveal a weak tone beside a strong one, while wider peaks can interfere with separating nearby tones.
Topic 6: Use lines to make a decision. Take-home: Choose the frequency feature that answers the question. Check the operating condition and the evidence for a physical cause.
Topic 7: Keep track of when. Take-home: Whole-record magnitude can hide order. Use a joint time and frequency view when the sequence or changing rate matters.

## 1. `cover` topic 0, cover, 1 min (ends at 1)
**Frequency-Domain Signal Analysis**
Screen: One wide image of two transparent repeating paths crossing into a single black trace.
Steps: Show the black trace first and keep the two paths muted until the introduction.
Data: illustration
Why here: Start with a representation students recognise from earlier parts.
Talk: We have been looking at readings in their time order. | Today we ask what keeps repeating inside those readings. | We will read the new picture and decide when it can mislead.

## 2. `road-map` topic 0, roadmap, 1 min (ends at 2)
**Seven ways to read a repeating signal**
Screen: Use the blue house panel and seven cards with drawings: overlay, matching tiles, line plot, ruler, taper, machine, timeline.
Steps: Reveal the seven cards in order, with their drawings visible from the first frame.
Data: illustration
Why here: The roadmap separates the calculation, its interpretation and the engineering decision.
Talk: We first learn the two views and how to move between them. | Then we see what changes as we record and process a signal. | The last two topics take us to decisions and their limits.

## 3. `why-this-part` topic 0, why, 1 min (ends at 3)
**Why should I learn frequency-domain signal analysis?**
Text: Many signals look like a tangle in time. The frequencies inside tell what makes them. / What did this view reveal on a power grid?
Labels: Schematic
Screen: One split drawing: a black tangled line joins a row of distinct coloured repeating marks. No measured axes. Moves: The dark leading point follows the tangled path from left to right in a two-second schematic pass; the two repeat paths roughly follow underneath.
Steps: Run the dark point along the tangled path, leaving a black stroke behind as the pale traces follow it. > Separate the pale traces into blue and orange loops that march right at different rates, then settle into distinct repeat rows. [Text 1] > Move one blue loop toward the grid icon and stop it beside the question while the two rows keep moving. [Text 2]
Data: illustration
Why here: A single picture gives the cases one common test: what can we learn by separating repetitions?
Talk: The coloured marks stand for different cycle rates. | Here the picture is schematic. The next case comes from recorded grid measurements. | Point to the rate distinction before naming the calculation.

## 4. `iberian-grid` topic 0, why, 2 min (ends at 5)
**An investigation found a 0.63 Hz oscillation before the blackout.**
Text: The 2025 Iberian grid investigation used an FFT on recorded measurements. / Finding: 0.63 Hz stood out. The blackout had several interacting causes (6.2). / What can a wind farm learn from its own disturbance?
Labels: Schematic / 0.63 Hz
Screen: A grid-generator rotor and an unscaled schematic oscillation strip stand above the result ruler. The strip uses the reported 0.63 Hz for timing only, with no recorded amplitude. Moves: the rotor turns clockwise at a slow schematic pace while a point runs rightward and completes an oscillation roughly every 1.6 screen seconds.
Steps: Start the rotor turning and move the oscillation point along its unscaled strip as the schematic measurement icons stream toward the investigation block. [Text 1] > Let the point finish its illustrated 0.63 Hz cycle; raise a result pin on the investigation ruler and leave the other-cause card beside it. [Text 2] > Keep the rotor turning and let the trace point continue toward the separate wind-farm question without simulating the outage. [Text 3]
Data: E1
Why here: The measured rate makes the extra view tangible while the causes card prevents a one-peak explanation.
Talk: This analysis took place after the outage. | The panel also describes a second oscillation at 0.2 Hz. | A detected oscillation is evidence about the grid, not a complete causal account.

## 5. `hornsea-drop` topic 0, why, 2 min (ends at 7)
**Hornsea One found a poorly damped electrical oscillation.**
Text: After a grid disturbance in 2019, the wind farm dropped from 799 MW to 62 MW. / Operator finding: electrical resonance below grid frequency (6.6). / What happens when a warning is recorded but missed?
Labels: Power (MW) / Schematic
Screen: Two reported MW endpoints beside a schematic turning turbine, with no continuous generation trajectory and no frequency number. Moves: the rotor turns clockwise once in three screen seconds while the two bars fill upward one at a time, each in one screen second.
Steps: Keep the blades turning and grow the two endpoint bars in order, retaining the 799 MW bar as the 62 MW bar rises. [Text 1] > Continue the steady schematic rotation while an unnumbered electrical-mode bracket extends below the grid-rate tick. [Text 2] > Carry the comparison from both bars to the neighbouring monitor icon while the blades keep turning. [Text 3]
Data: E10
Why here: The two power endpoints establish the scale of the event, while the bracket conveys only the reported frequency relation.
Talk: The operator reported insufficient damping and later updated the control software. | The checked passage gives no numerical frequency for the oscillation. | A power station also tripped during the event.

## 6. `rotor-warning` topic 0, why, 2 min (ends at 9)
**A helicopter monitor recorded a warning that was missed.**
Text: Tail rotor bearing exceedances were missed in the night check. Yaw control was lost during landing the next day. / Report: the tool's presentation contributed to the missed check (6.6). / Can a model put the analysis step to work?
Labels: 27 December 2016 / Next day / Schematic
Screen: Schematic helicopter seen from the side with an enlarged tail rotor bearing beside it. No monitoring display and no measured value. Moves: the main and tail rotors turn all the time, slowed; in the enlarged bearing the inner ring turns clockwise once in 2 s and the balls roll round with it.
Steps: Start both rotors and zoom into the tail rotor: the inner ring turns and the balls roll while the date marker reaches the night check. > Keep the bearing turning. A warning mark rises from it and slides past the night check without stopping there. [Text 1] > Bring the mark back to the display through which it had to be read, while the balls keep rolling. [Text 2] > Zoom out to the turning rotors and let the trace of one rotor turn run on towards the question. [Text 3]
Data: E4
Why here: The time order shows why an analysis result needs to be visible to its intended reader.
Talk: There were no injuries. | The investigation identifies presentation as an issue. | The source passage does not tell us what calculation the monitor used.

## 7. `fnet-model` topic 0, why, 2 min (ends at 11)
**FNet trained faster with a trade-off in accuracy.**
Text: FNet used a Fourier step to mix words. It reached 92–97% of BERT accuracy on GLUE. / Benchmark: 80% faster GPU training at 512 tokens (6.2, 6.6). / Does AI make frequency analysis unnecessary?
Labels: Word inputs / Fourier mixing / Benchmark / Schematic
Screen: Two metric cards at right of an input-to-mixer flow. No speed axis or extrapolation. Moves: Discrete word tiles move left to right through the mixing block at an even display pace of one tile about every quarter second.
Steps: Move the first word tiles along parallel paths toward the mixing block while the next tokens enter behind them. > Pass the tiles through the Fourier block and fan the mixed tile glyphs across the output positions. > Carry mixed tiles past a vertical benchmark marker while its accuracy scale grows to the reported GLUE comparison. [Text 1] > Carry the second result tag down into the GPU card, moving the 512-token condition with it. [Text 2] > Run an arrow from the mixed outputs to the next audio-model question and leave both benchmark cards visible. [Text 3]
Data: E2
Why here: The measured gain and relative accuracy share the frame so students can judge both.
Talk: This is an experiment with a language model. | The Fourier step here mixes word representations. | Keep the result attached to GLUE and the stated GPU input length.

## 8. `ai-objection` topic 0, why, 2 min (ends at 13)
**Does AI make frequency analysis unnecessary?**
Text: On six audio tasks, a learned input stage had no clear accuracy advantage over a fixed mel spectrogram. / Studies differ. This comparison supports keeping the fixed option (6.6). / When does a frequency match fail to explain the cause?
Labels: Fixed input / Learned input / Schematic
Screen: One schematic sound wave feeds two filter banks: one with fixed shapes, one whose shapes can change. No scores. Moves: the wave runs from left to right into both banks, one screen width in 3 s; both feature pictures scroll at the same speed.
Steps: Run the same wave into both banks and let each bank draw its feature picture column by column. > The learned bank's shapes shift and widen while the fixed ones stay; both pictures keep scrolling into the study's comparison. [Text 1] > Slow the scrolling so students can compare the two routes, with no winner marked. [Text 2] > Let the wave run on past both banks towards the next question. [Text 3]
Data: E3
Why here: A fair comparison makes the objection concrete and leaves room for results from other tasks.
Talk: The fixed view summarises changing frequency content. | The earlier LEAF study reported 76.9% versus 73.9% averaged over its eight tasks. | The results differ across papers, so this is a choice to evaluate for each task.

## 9. `tacoma-cause` topic 0, why, 2 min (ends at 15)
**A matching frequency does not establish the cause.**
Text: Tacoma Narrows collapsed in 1940. The study describes forces fed by the bridge's own motion. / Finding: self-excited motion drove the final failure (6.6). / How do we put the repeating parts into a picture?
Labels: Schematic / Bridge motion / Wind forces
Screen: Single bridge cross-section with arrows between motion and wind force; no wind speed, frequency or reconstructed trajectory. Moves: A schematic cross-section makes a gentle clockwise and anticlockwise twist over two screen seconds per cycle; this is not a measured period.
Steps: Twist the schematic cross-section gently clockwise away from level, then draw its outline back towards the level reference. [Text 1] > Advance arrowheads from the moving deck to the wind-force marker and back to the deck on the next turn. [Text 2] > Follow one return arrow around the loop before stopping the cross-section at its reference position for the question. [Text 3]
Data: E6
Why here: The feedback arrows distinguish an explanation of the cause from a description of what repeats.
Talk: The paper argues against the simple forced-resonance account of this final failure. | Other bridges can still respond strongly near a natural frequency. | We start by learning what a frequency picture actually says.

## 10. `outline-repeats` topic 1, outline, 1 min (ends at 16)
**See what repeats**
Screen: Blue house panel and seven cards. First card shows two views.
Steps: Show current card at full strength and future cards at 40%.
Data: illustration
Why here: Anchor each view to a question.
Talk: We already know readings in time order. | Today we look at repeat rates. | Keep both pictures in mind.

## 11. `why-probe` topic 1, why, 1.3 min (ends at 17.3)
**Why learn two views? A solar probe study found two slow peaks.**
Text: A 2025 preprint reports two peaks at 3.1–3.2 mHz near 9.9 solar radii. / The frequency view exposes a rate corresponding to about one repeat in five minutes.
Labels: Schematic / Frequency (mHz) / Time
Screen: Schematic time wave above a frequency ruler marked with the reported 3.1–3.2 mHz interval. No measured trace. Moves: A point draws the schematic cycle left to right in two screen seconds; it does not replay the probe's measurements.
Steps: Move the probe glyph rightward along its conceptual path toward the distance pin. > Grow two peak markers upward inside the reported interval as an analysis cursor scans the rate ruler. [Text 1] > Draw one schematic repeat from left to right under a moving tip and measure the time with a bracket that follows it. [Text 2]
Data: E11
Why here: The rate picture gives a readout the time trace alone would require counting to get.
Talk: The authors call the detection promising. | The abstract describes two peaks. | We can read a rate directly once the signal is represented by rates.

## 12. `clock-stamps` topic 1, analogy, 1.5 min (ends at 18.8)
**Two clocks can keep different beats.**
Labels: Blue clock / Orange clock
Remember: One motion can be described by when things happen or by how often they repeat.
Screen: Silent clock faces with a common one-second sweep and stamp rows. Moves: Both hands turn clockwise during the same two-second display sweep, with each return recording one stamp.
Steps: Begin the clockwise hand rotations at the top and move the second's sweep marker away from the zero mark. > Turn the blue hand three times and the orange eight during the sweep; stamp each return. > Slide the counts to separate cards at right while leaving the ordered stamps in place. [Remember]
Data: synthetic: A rates as clocks
Why here: Hands model cycles, stamps their endings, and cards the counts in a fixed interval.
Talk: The stamps keep the order of events. | The cards keep the number of events. | Two clock faces are visible here, while a sensor may give one mixed record.

## 13. `cycles-per-second` topic 1, definition, 1.2 min (ends at 20)
**Frequency is the number of cycles per second.**
Text: 3 cycles ÷ 1 s = 3 Hz. / Count cycles, then divide by the time measured in seconds.
Labels: Blue clock
Remember: To report hertz, divide complete repeats by elapsed seconds.
Screen: Blue stamp row above a one-second bracket and division tray. Moves: Replay the blue hand clockwise at one turn per screen second, dropping a stamp at each return before the count moves to the division.
Steps: Start the blue hand turning clockwise and add a stamp at the top of each completed turn. > Accumulate all three marks, carry the count and time into the quotient and attach 3 Hz to the moving hand's card. [Text 1] > Replay the three turns and advance the elapsed-time pointer alongside the running count. [Text 2] [Remember]
Data: synthetic: A blue rate
Why here: The denominator shows why counting alone is insufficient.
Talk: One cycle returns to the same position and direction. | Hertz means cycles per second. | Now we will find how long a single turn takes.

## 14. `seconds-per-cycle` topic 1, definition, 1.1 min (ends at 21.1)
**The period is the time for one cycle.**
Text: 1 s ÷ 8 cycles = 0.125 s per cycle. / At 3 Hz each cycle lasts longer than at 8 Hz.
Labels: Orange clock
Remember: For a steady repeat, multiply frequency and period to get one.
Screen: Orange stamps aligned above the 0–1 s ruler, first interval bracketed. Moves: The orange return marks advance from left to right over two screen seconds, with the moving gap bracket tracking adjacent marks.
Steps: Move a counting marker through the eight equal gaps, stretching a bracket under each gap as the orange stamp arrives. > Move the whole time and count into the quotient and place the result on the first gap. [Text 1] > Sweep a blue gap bracket beside the orange one on the common time ruler to compare their spans. [Text 2] [Remember]
Data: synthetic: A orange rate
Why here: One interval is the reciprocal of the rate.
Talk: This division assumes equal spacing. | Faster repeats have shorter gaps. | Choose equivalent points to measure one cycle of a wave.

## 15. `read-time` topic 1, definition, 1.3 min (ends at 22.4)
**The time domain shows a reading as it changes over time.**
Text: The blue wave repeats three times in 1 s. / At each dot, read the horizontal time and the vertical value.
Labels: Time (s) / Reading (units) / Slowed playback
Remember: Each point answers what the value was at a given time.
Screen: Blue A curve on 0–1 s and −2 to 2 units axes. Moves: The marker draws the curve left to right over three screen seconds, labelling the playback as slowed.
Steps: Move the front point away from the initial crest and extend a guide from its current position to the time axis. > Sweep through the three repeats while the cursor draws the curve and brackets the full time. [Text 1] > Move a dot along the trace and stretch its horizontal and vertical guides until both coordinate readings are visible. [Text 2] [Remember]
Data: synthetic: A blue tone
Why here: The familiar plot supplies the comparison for the next axes.
Talk: Read the time under a point. | Read the sensor value to the left. | Both coordinates change as the cursor moves.

## 16. `read-rates` topic 1, definition, 1.2 min (ends at 23.6)
**The frequency domain puts repeat rates on a hertz axis.**
Text: Three repeats per second give a blue line at 3 Hz.
Labels: Frequency (Hz) / Size (units) / Slowed playback
Remember: The horizontal coordinate of a frequency-domain plot gives a rate, independent of when it occurred.
Screen: Blue A inset beside axes 0–10 Hz, 0–2 units. Moves: The waveform front traces one second of signal in three screen seconds, then the tip hands off to the rate counter moving right.
Steps: Count crest returns in the inset and move the resulting blue rate tag onto the hertz ruler. > Grow the blue line upward while keeping its base at 3 Hz and stop the tip at the component size. [Text 1] [Remember]
Data: synthetic: A blue tone
Why here: A new horizontal coordinate distinguishes the two views.
Talk: The coordinate names a rate. | The line height needs its own unit. | The same picture can hold other repeat rates.

## 17. `name-spectrum` topic 1, definition, 1.2 min (ends at 24.8)
**A spectrum shows how a signal is spread across frequencies.**
Text: Here the line heights are 2 units at 3 Hz and 1 unit at 8 Hz.
Labels: Frequency (Hz) / Size (units)
Remember: A spectrum names the horizontal rates and needs a vertical scale to say what each line shows.
Screen: A stems on 0–10 Hz and 0–2 units, blue and orange. Moves: The two component strip tips travel left to right over one screen second and the corresponding stems grow from the ruler in an upward sweep.
Steps: Draw the blue and orange component strips as their tips move right, then lower their reference swatches onto 3 and 8 Hz. > Lift each stem to its own labelled height and hold both reference swatches in place. [Text 1] [Remember]
Data: synthetic: A
Why here: The line view gives the general term a concrete example.
Talk: Read position then height. | This scale shows size. | Later a vertical scale will show power or angle.

## 18. `why-tides` topic 1, why, 1.1 min (ends at 25.9)
**Why learn sinusoidal components? NOAA adds them to predict tides.**
Text: NOAA describes summing 37 cosine constituents to predict the tide. / Simple repeating shapes can combine into a complicated prediction.
Labels: Schematic / Constituents / Predicted tide
Screen: Curved glyphs with a 37 badge feed a schematic tide curve. Moves: Schematic constituent front points run left to right together in three screen seconds; the sum front advances at the same pace.
Steps: Begin with moving blue and orange tips on schematic representative constituents, and retain the 37-constituent badge. > Bring the tips to the summing junction and move one output tip rightward to draw the schematic summed tide. [Text 1] > Keep the constituent tips moving and track the summed tip across a crest that is larger than either illustrated contribution there. [Text 2]
Data: E12
Why here: The tide needs a shape that can combine with other repeating shapes.
Talk: NOAA gives each constituent a size and shift. | M2 is the largest lunar constituent described. | The resulting tide curve here illustrates the idea.

## 19. `wheel-shadow` topic 1, analogy, 1.3 min (ends at 27.2)
**A turning wheel makes a smoothly moving shadow.**
Labels: Wheel / Vertical shadow
Remember: Tracking one coordinate of steady rotation gives the shape of a sinusoid.
Screen: Blue bead on a wheel; its horizontal projection marks a vertical ruler. Moves: The wheel turns clockwise in two screen seconds per turn and the shadow tracks its vertical coordinate throughout.
Steps: Turn the wheel away from the top mark so the blue bead begins descending and its shadow immediately follows on the ruler. > Turn steadily while the ruler mark follows only the height, slowing at the top and bottom. [Remember]
Data: illustration
Why here: Rotation models repeating angle, and the shadow models one measured coordinate.
Talk: Follow the vertical motion. | The wheel moves at a steady rate. | Tides have no wheel, but a constituent has this smooth shape.

## 20. `smooth-wave` topic 1, definition, 1.2 min (ends at 28.4)
**A sinusoid has the smooth repeating shape of a rotating shadow.**
Text: At 3 Hz it completes three cycles in 1 s. / The centre line stays fixed as the curve turns smoothly at each extreme.
Labels: Time (s) / Reading (units) / Slowed playback
Remember: Each cycle of a sinusoid repeats the same shape and height.
Screen: Blue A curve, 0–1 s and −2 to 2; wheel inset projects height. Moves: Turn the wheel clockwise once per screen second while the curve advances right in lockstep, using one full trace cycle per turn.
Steps: Move the wheel bead away from its crest and project its falling height onto the beginning of the plot. > Advance the reading cursor for one second while counting each return to the top. [Text 1] > Keep both the wheel and drawn trace moving as the cursor passes the two extremes and the centre again. [Text 2] [Remember]
Data: synthetic: A blue tone
Why here: The moving height becomes a waveform with axes and rate.
Talk: The rotation speed stays constant. | The height changes slowly near each extreme. | A change of starting point gives the same shape shifted.

## 21. `why-wingbeat` topic 1, why, 1.3 min (ends at 29.7)
**Why learn the fundamental? A phone hears a mosquito's wingbeat.**
Text: The study shows overtones above the wingbeat. One species median was 264 Hz. / Identifying the base repeat tells which line can represent the wings.
Labels: Schematic / Phone microphone / 264 Hz median
Screen: Phone and insect drawing by a study median card and unnumbered overtone annotation. Moves: The mosquito wings flap schematically down and up once per screen second to depict the action; that is not a rate inferred for the illustrated insect.
Steps: Flap the schematic wings slowly; as each reaches the top, send a signal pulse towards the microphone glyph. > Grow the 264 Hz median pin on the separate study ruler and slide the unscaled overtone annotation above it. [Text 1] > Carry a wingbeat pulse into the microphone once more as the cursor returns to the reported base-rate pin. [Text 2]
Data: E13
Why here: A wingbeat supplies a physical explanation for a base repeat.
Talk: 264 Hz is a species median in the figure. | Species ranges overlap. | The method also uses place and time.

## 22. `linked-wheels` topic 1, analogy, 1.2 min (ends at 30.9)
**The linked wheels return together after one slow turn.**
Labels: Blue wheel / Orange wheel
Remember: The fundamental describes how often the whole pattern returns.
Screen: Marked blue and orange wheels linked at two orange turns per blue turn. Moves: The blue wheel turns clockwise in two screen seconds while orange turns twice as fast; keep both phase marks in view.
Steps: Set both arrows upright, then stop at a half blue turn with the orange arrow upright again. > Complete the blue turn and flash both top markers to indicate the first joint return. [Remember]
Data: illustration
Why here: The joint return models the complete repeat and tooth ratio models a whole-number multiple.
Talk: Watch both arrows. | The orange one returns early on its own. | Components in a signal need no physical gears to have related rates.

## 23. `motor-base` topic 1, definition, 1.2 min (ends at 32.1)
**The fundamental frequency is the rate of the full pattern's repeat.**
Text: Motor: 1,500 turns per minute ÷ 60 = 25 Hz.
Labels: Motor shaft / Slowed playback
Remember: Find the repeat of the whole pattern before assigning a line to its base rate.
Screen: Blue shaft icon with a marked turn and a minute-to-second division tray. Moves: A paint mark rotates clockwise once per screen second on the shaft, labelled slowed. Carry its turn tally into the arithmetic.
Steps: Rotate the shaft mark through one turn and move the minute count into the upper part of the division tray. > Slide the number of seconds under the minute count, then return the 25 Hz result to the shaft while its paint mark keeps rotating. [Text 1] [Remember]
Data: synthetic: M
Why here: The shaft gives a known baseline for reading the mixed signal later.
Talk: In this motor the pattern repeats in one turn. | The biggest line can belong to another part of the shape. | The next idea uses the base to locate other lines.

## 24. `why-neutral` topic 1, why, 1.2 min (ends at 33.3)
**Why learn harmonics? Distorted loads can add neutral current.**
Text: An NIH bulletin explains third harmonics can increase neutral current in 60 Hz systems. / Separate the third multiple to account for extra current in the neutral.
Labels: Schematic / Nonlinear loads / Neutral wire
Screen: Shared neutral wire joined to schematic loads, no current heights. Moves: Schematic current chevrons travel toward the load and back through the neutral over two screen seconds; the flow speed is only illustrative.
Steps: Move blue chevrons along the supply paths from the source, keeping the shared neutral path visible underneath. > Send orange chevrons back along the neutral and move the bulletin's third-harmonic label with that flow. [Text 1] > Trace the orange contribution from the schematic loads into the common neutral while leaving the ordinary supply path blue. [Text 2]
Data: E14
Why here: The multiple matters for a specific conductor in the design.
Talk: This is a technical bulletin. | The claim concerns extra current. | Our motor example gives a simple way to locate the multiples.

## 25. `motor-multiples` topic 1, definition, 0.7 min (ends at 34)
**A harmonic is a whole-number multiple of the fundamental frequency.**
Text: 2 × 25 Hz = 50 Hz. The third harmonic is at 75 Hz.
Labels: Frequency (Hz) / Size (units) / Slowed playback
Remember: Read harmonic number from frequency divided by the known base rate.
Screen: Plain graph design. Left, three stacked traces of the motor record M over one shaft turn, 0–0.04 s: blue 25 Hz, orange 50 Hz, purple 75 Hz. Right, one frequency graph, 0–80 Hz and 0–1 unit. Moves: One time cursor runs from left to right through all three traces in 4 s, slowed, and draws them together, again and again.
Steps: The cursor draws one blue cycle from 0 to 0.04 s; when the cycle closes, its line rises at 25 Hz. > The cursor runs again: orange closes two cycles and purple three in the same time. Each closed cycle leaves a mark; one, two and three 25 Hz steps reach along the frequency axis and lift the lines at 50 and 75 Hz. [Text 1] [Remember]
Data: synthetic: M
Why here: Counting cycles in the same time shows what the multiple means; the line height does not assign the number.
Talk: The fundamental is the first harmonic. | A multiple can have zero height. | The stem heights describe the particular motor waveform.

## 26. `same-note` topic 1, definition, 0.7 min (ends at 34.7)
**Two instruments can share one note but have different harmonics.**
Text: Both notes repeat 220 times each second. The fundamental is 220 Hz. / The harmonics stand at the same frequencies. Only their sizes differ.
Labels: Flute / Violin / Synthetic example / Frequency (Hz) / Size (units)
Remember: Same fundamental, same line positions; different line heights change the wave shape and the sound.
Screen: A flute player and a violin player, flat drawings, one above the other. From each instrument runs its sound wave (record N, example sizes, not measured) and ends in a frequency graph with lines at 220, 440, 660 and 880 Hz, 0–1 unit. Flute sizes 1, 0.3, 0.1, 0.05; violin sizes 1, 0.8, 0.6, 0.5. Moves: The bow strokes back and forth, the flutist breathes, and both waves run without stopping, slowed, with their repeats in step.
Steps: The flute sounds: its smooth wave runs out of the instrument, and the first line rises at 220 Hz with small lines after it. The violin waits in pale outline. > The violin joins with the same note. Marks at each repeat meet on one shared vertical guide: same repeat time, different wave shape. Its first line rises at 220 Hz. [Text 1] > The 440, 660 and 880 Hz lines of the violin rise much higher than those of the flute, at the same places, and the waves keep running. [Text 2] [Remember]
Data: synthetic: N, 220 Hz fundamental; harmonic sizes flute 1, 0.3, 0.1, 0.05 and violin 1, 0.8, 0.6, 0.5 are chosen for the example, not measured
Why here: Students know that instruments sound different on the same note; the graph shows where that difference lies.
Talk: The same fundamental gives the same pitch. | Different harmonic sizes give a different wave shape and a different sound. | The sizes are example values. Real instruments change with the note and the player.

## 27. `joint-repeat` topic 1, limits, 1.3 min (ends at 36)
**The lowest visible line need not be the base rate.**
Text: The 3 Hz and 8 Hz components first return together after 1 s.
Labels: Blue 3 Hz / Orange 8 Hz / Time (s) / Slowed playback
Remember: A pattern can repeat at a base rate even when no line appears there.
Screen: A traces stacked from 0 to 1 s, showing both starts and repeat marks. Moves: Both tracked points travel left to right across one simulated second in four screen seconds; each prints a mark when it returns to its starting phase.
Steps: Advance a shared cursor and stamp returns on each trace independently while it moves right. > Sweep the shared guide to the one-second edge when both points first return, connecting those crests across the panels. [Text 1] [Remember]
Data: synthetic: A; gcd(3,8)=1
Why here: The joint repeat and the line locations are different facts about A.
Talk: Both rate counts are whole numbers over a second. | The mixture has no 1 Hz component. | Next we build a different repeating shape from related rates.

## 28. `why-fan` topic 1, why, 1.3 min (ends at 37.3)
**Why learn amplitude and phase? A fan changed in both.**
Text: Before a trial weight: 5.6 mils peak-to-peak at 135°. After: 3.3 mils at 238°. / A balancing decision needs the change in size and the change in angle.
Labels: Before trial / After trial / Schematic
Screen: Two arrows on the same polar ruler, referenced to one zero direction. Moves: The sourced measurement vectors extend radially at a uniform rate over one screen second each; a schematic fan icon turns steadily clockwise beside them.
Steps: Spin the schematic fan slowly clockwise while the before arrow grows radially to 5.6 mils at 135 degrees. > Draw the after arrow separately at 3.3 mils and 238 degrees and hold the two readings. [Text 1] > Sweep a curved guide from the first angle to the second while the two radial lengths remain fixed for comparison. [Text 2]
Data: E15
Why here: Two independent changes give the measurements different jobs.
Talk: A mil is a thousandth of an inch. | The report gives peak-to-peak values. | The trial was one step of balancing.

## 29. `swing-pair` topic 1, analogy, 1.3 min (ends at 38.6)
**Equal swings can reach the end at different moments.**
Labels: Blue swing / Orange swing
Remember: Two components can have the same amplitude and different phase.
Screen: Two side-view swings with matching centre-to-end rulers. Moves: Each seat sweeps through its arc and returns in two screen seconds, maintaining the different position within its cycle.
Steps: Start blue at its far end and orange at the centre, then move them at a shared rhythm. > Continue both swings until orange reaches its far point and blue passes centre, then freeze both excursions on their rulers. [Remember]
Data: illustration
Why here: Distance models size and place in the rhythm models relative starting position.
Talk: First compare distance from centre. | Then compare when the ends are reached. | The swings illustrate these two properties without modelling a perfect sine.

## 30. `from-centre` topic 1, definition, 1.1 min (ends at 39.7)
**Amplitude is the largest distance from a sinusoid's centre.**
Text: The blue wave reaches +2 and −2 units. Amplitude is 2 units. / Measure from the centre to one extreme, in the reading's units.
Labels: Time (s) / Reading (units) / Slowed playback
Remember: For a sinusoid, peak-to-peak height is twice the amplitude.
Screen: A blue, 0–1 s and −2 to 2 units with zero horizontal guide. Moves: The leading blue point traverses the three waveform cycles left to right in three screen seconds; the bracket rises only once the point reaches its crest.
Steps: Trace the wave and pin dots at the positive and negative extreme on the same ruler. > Lift a bracket from centre to the top extreme and copy its length to the result tag. [Text 1] > Bring the centre-to-crest bracket back onto the moving blue curve and compare it to the full-height dashed bracket. [Text 2] [Remember]
Data: synthetic: A blue
Why here: The centre bracket fixes the convention for line heights.
Talk: Compare the bracket to the entire height. | Peak-to-peak uses both sides. | The curve can shift without changing this distance.

## 31. `where-cycle-starts` topic 1, definition, 1.3 min (ends at 41)
**Phase says where a sinusoid starts in its cycle.**
Text: A quarter turn of the 360° cycle is 90°. / Measure the angle from the reference position at the shared start time.
Labels: Reference cosine / Shifted cosine
Remember: Compare phases using the same time origin and reference wave.
Screen: Blue solid and dashed wheels beside corresponding one-cycle traces. Moves: The reference and shifted wheels rotate clockwise with equal two-screen-second turns after the dashed hand's start offset is applied.
Steps: Rotate both solid and dashed markers together until they meet the same reference, then project their moving heights onto the aligned plot guides. > Move dashed marker a quarter turn and connect its new projected height to its shifted trace. [Text 1] > Swing the dashed marker through its quarter turn as the solid reference line stays fixed at the shared start. [Text 2] [Remember]
Data: synthetic: B quarter-cycle shift illustrated
Why here: The rotation relates the angle unit to the waveform at a shared start time.
Talk: We need a reference shape and time origin. | A full rotation returns to the same position. | Two equal-size waves can have different first samples.

## 32. `why-constituents` topic 1, why, 1.3 min (ends at 42.3)
**Why learn decomposition? Tide prediction needs separate constituents.**
Text: NOAA describes a historical method estimating tidal constants from 15- or 29-day records. / Decomposition estimates the separate contributions from a tide that already contains them.
Labels: Record length / Tidal constants / Schematic
Screen: Schematic harbour wall with a floating tide gauge; the recorded curve runs beside it over a day ruler marked 15 and 29. No heights. Moves: the water and the float rise and fall together, one tide in 2 s (strongly speeded up), and the pen draws the curve from left to right.
Steps: Water lifts and lowers the float, and the pen draws the running tide curve. > The record runs on past the 15-day and 29-day marks while the water keeps moving. [Text 1] > Two smooth waves glide down out of the finished curve onto their own tracks and keep running at their own rates. [Text 2]
Data: E16
Why here: The case distinguishes estimating contributions from summing already known ones.
Talk: The report calls least squares its primary method. | The older method is the one shown here. | We use a known mixture for a transparent example.

## 33. `split-the-curve` topic 1, definition, 1.4 min (ends at 43.7)
**Frequency decomposition separates a signal into repeating components.**
Text: This mixture contains the blue 3 Hz and orange 8 Hz waves. / At each time, add the two readings to get the mixture.
Labels: Original / Components / Time (s) / Slowed playback
Remember: Add the separated components point by point to recover this mixture.
Screen: A black mixture and separate stacked components on 0–1 s and ±3-unit axes. Moves: One cursor moves left to right across all three plots in three screen seconds; traces grow at the cursor and vertical signed copies track it.
Steps: Draw the combined black trace, then bring one vertical cursor through all the panels. > Reveal blue and orange traces and stack their signed heights at the cursor to match the original. [Text 1] > Slide the shared cursor along the signals and stack the two moving height markers on the combined curve. [Text 2] [Remember]
Data: synthetic: A at 64 samples/s
Why here: The common cursor verifies that the two descriptions agree point by point.
Talk: We built this mixture so we know the ingredients. | For a measured record the ingredients must be estimated. | Use the next switch to test which parts of the picture change.

## 34. `add-eight-hz` topic 1, before_after, 2.2 min (ends at 45.9)
**Adding the orange tone adds one line to the spectrum.**
Text: The orange 8 Hz line reaches 1 unit. The blue 3 Hz line stays at 2 units.
Labels: Time (s) / Reading (units) / Frequency (Hz) / Size (units) / Slowed playback
Remember: In this record the added tone changes the time trace and introduces a new line.
Screen: A time axes 0–1 s and ±3 units; rate axes 0–10 Hz and 0–2 units. Moves: A one-second record is traced left to right in four screen seconds, with stems changing in sync when a component is switched.
Steps: Run the blue three-cycle trace across the left panel and grow its 3 Hz stem from the fixed ruler while the switch is off. > Toggle on to add the orange waveform to the trace while raising only the orange stem. [Text 1] > Toggle off and fade the orange items together while the blue stem never changes. [Remember]
Slider: Add 8 Hz switch; start off. Lock both axes.
Data: synthetic: A
Why here: A change in the signal and its representation can be compared without changing axes.
Talk: Watch the blue stem first. | Then compare the black mixture to the original blue curve. | The two line heights say how much of each component is present.

## 35. `outline-fourier` topic 2, outline, 0.8 min (ends at 46.7)
**Find the repeating parts**
Screen: Current card shows matching tiles above the blue house panel; future cards pale.
Steps: Light the second card while preserving the first card and the future card tints.
Data: illustration
Why here: Separate the mathematical output from the route used to compute it.
Talk: Start with building a repeating shape. | Then reverse the question for a finite record. | Finally compare two ways to get the same numbers.

## 36. `why-square` topic 2, why, 1.1 min (ends at 47.8)
**Why learn Fourier series? A square shape can be built from waves.**
Text: A university demonstration uses the first, third and fifth sine harmonics to approximate a square wave. / The smooth harmonics build different parts of the square shape together.
Labels: Demonstration / Schematic
Screen: Schematic square target over the three stages shown by the university; no new numeric tags. Moves: Three schematic sine fronts advance to the right together over three screen seconds per base cycle; the sum grows at the same leading vertical cursor.
Steps: Run the leading points across the first sine contribution and square target together, drawing both curves in one sweep. > Draw the third and then fifth contributions beside the moving sum front so each pass ends with its own overshoot. [Text 1] > Move the sum point across a relatively flat region and through the jump so the added contributions and remaining overshoot can be compared. [Text 2]
Data: E17
Why here: The demonstration shows visibly how the added terms affect the shape.
Talk: This is a calculated university demonstration. | The sum uses odd terms in this case. | Watch the jump as well as the flat part.

## 37. `layer-cutouts` topic 2, analogy, 1.2 min (ends at 49)
**Layered cutouts can build a silhouette with flat ledges.**
Labels: Target / Blue layer / Orange layer
Remember: Fourier series builds a repeating shape by adding component shapes at related rates.
Screen: Stack flexible signed silhouette strips below a square-edged target cutout. Moves: Each signed layer enters from below at a uniform speed over one screen second and stops against the prior layer before the edge is traced.
Steps: Slide the broad blue silhouette up to the faint target, keeping their centre guides aligned. > Move the orange correction in from below and trace where its signed increment changes the top edge. > Fit another narrower correction near the corners and hold the small protrusions there. [Remember]
Data: illustration
Why here: Layers are signed contributions, target is the square wave, and the combined edge is their sum.
Talk: Each layer adds or removes height. | Craft layers could make an exact corner by cutting it. | Smooth wave layers can only approach the sharp jump.

## 38. `odd-series` topic 2, definition, 1.6 min (ends at 50.6)
**A Fourier series builds a repeating shape from harmonics.**
Text: Square wave of height 1: add odd harmonics with amplitude 4 ÷ (π × harmonic number). / First four heights: 1.27, 0.42, 0.25, 0.18.
Labels: Target / Sum / One cycle / Slowed playback
Remember: The square-wave approximation uses smaller contributions at higher odd harmonic numbers.
Screen: One square-wave cycle on 0–1 cycle, ±1.4 units; blue then orange then purple and teal waves. Moves: Points on the component curves travel left to right during a three-screen-second sweep of a common cycle; the running sum follows them.
Steps: Start with the square target and move the first harmonic number into the denominator. [Text 1] > Add waves of order three, five and seven with their labelled heights and redraw the sum after each. [Text 2] [Remember]
Data: synthetic: D; square wave ±1, sine coefficients 4/(πk)
Why here: The term sequence shows both the rates and sizes required by this target.
Talk: π is the circle constant. | The harmonic number is one, three, five or seven here. | Other repeating shapes need different terms and may include even multiples.

## 39. `jump-overshoot` topic 2, limits, 1.4 min (ends at 52)
**More terms narrow the overshoot near a jump.**
Text: The peak stays near 1.18 as more odd terms are added.
Labels: Target height 1 / Sum / Near the jump / Slowed playback
Remember: Adding more terms improves the fit away from a sharp jump while an overshoot remains near it.
Screen: Same square-wave plot zoomed about one edge; put the target level at 1 and track peak height. Moves: A shared moving tip sweeps right over two screen seconds at each selected order, drawing the approximation and its narrowing overshoot region.
Steps: Trace the one-term approximation with the moving point, exposing the overshoot against the fixed dashed target as it passes the plateau. > Advance through the checked odd-term sums up to order 49 and trace how the peak approaches the jump. [Text 1] [Remember]
Data: synthetic: D, checked maxima for orders 1, 3, 9 and 49
Why here: Students see why a sharper fit does not erase the overshoot.
Talk: The affected region shrinks as we add more terms. | The peak still rises above the target. | A different starting problem asks us to find the component contributions.

## 40. `why-nmr` topic 2, why, 1.3 min (ends at 53.3)
**Why learn the Fourier Transform? An NMR measurement got faster.**
Text: The Nobel profile contrasts about 1 second with thousands of seconds for typical proton spectra at 1 Hz resolution. / One combined time response can give many spectral contributions at once.
Labels: Scan frequencies / Pulse and transform / Schematic
Screen: Two schematic lanes. Above: a frequency pointer scans step by step. Below: a pulse starts a ringing signal. No measured spectrum. Moves: the pointer creeps right along the upper ruler while in the lower lane a ringing wave runs left to right and dies away in 2 s. The two speeds only illustrate slow and fast.
Steps: The upper pointer creeps along the ruler, one position after another. > A pulse hits the lower sample; its response rings and fades while the upper pointer has hardly moved. [Text 1] > The ringing wave folds into the transform and several schematic lines rise together from the lower ruler. [Text 2]
Data: E18
Why here: The comparison gives a reason to calculate many contributions from a time response.
Talk: This is a typical proton example in the profile. | One pulse creates a combined response. | Transforming that response gives the basic information formerly gathered by scanning.

## 41. `matching-overlay` topic 2, analogy, 1.4 min (ends at 54.7)
**A matching stencil lines up with a repeating trim.**
Labels: Trim / Test stencil
Remember: A transform tests for repeating parts by measuring how well the record matches test waves.
Screen: Blue alternating trim on a wall and two stencils with different repeat spacings. Moves: Slide the stencil from left to right in two screen seconds per pass while aligned and opposing marks feed signed counters vertically.
Steps: Slide the evenly spaced stencil over the trim until its marked cutouts align over the blue pattern. > Swap in the different spacing and show the marks drifting out of alignment along the trim. > Slide the aligned patches together, making tally chips fall into the shared bin or cancel when their marks oppose. [Remember]
Data: illustration
Why here: Trim is the signal, stencil is the test wave, and signed chips are contributions to the match.
Talk: The stencil tries one spacing at a time. | The signed tally lets opposite patches cancel. | An actual transform compares smooth waves, and there is also a shifted test.

## 42. `continuous-transform` topic 2, definition, 1.5 min (ends at 56.2)
**The Fourier Transform describes a continuous signal by frequency.**
Text: For each test rate, multiply by a matching wave and add contributions across all time.
Labels: Continuous time / Test rate (Hz) / Match
Remember: The continuous-time transform gives a result over a continuous range of test rates.
Screen: Continuous pulse shape with arrows at both time ends; right panel frequency ruler continuous. Multiplication shown as aligned height pairs. Moves: The chosen test wave and the signal have leading points that advance left to right in synchronized display time, sweeping the visible region in three seconds.
Steps: Show a pulse on a time axis that extends both ways, with the test wave drawn under it. > Slide paired heights into signed products, then move their continuous sum to the selected point on the rate axis. [Text 1] [Remember]
Data: illustration; continuous pulse and test
Why here: The uninterrupted axes distinguish the ideal transform from sampling a finite list.
Talk: The continuous-time model is defined for all time and may be zero outside a short interval. | At a chosen rate a second shifted test records the other part of the match. | The list from a recorder needs a related finite calculation.

## 43. `why-clock-dft` topic 2, why, 1.1 min (ends at 57.3)
**Why learn the DFT? Clock measurements come in finite records.**
Text: NIST describes computing discrete spectral values from a finite sampled time record. / The DFT gives a digital instrument a result at each tested rate.
Labels: Schematic / Finite record / Discrete values
Screen: Schematic clock with a sweeping hand, a running wavy reading below it and an empty frequency ruler. No measured values. Moves: the hand turns clockwise once in 4 s; every tick drops one dot onto the reading that runs from right to left.
Steps: The hand turns and each tick drops one dot onto the running reading. > Two edges close around the dots: the record is finite. The dots slide into the DFT and separate lines rise one after another. [Text 1] > A pointer hops from one tested rate to the next and never stops between them, while the clock keeps turning. [Text 2]
Data: E19
Why here: The clock reference motivates the move to a finite input and output.
Talk: NIST describes a measurement method. | These dots demonstrate the structure of the method. | We can do the same matching idea on four numbers by hand.

## 44. `hand-dft` topic 2, definition, 2.4 min (ends at 59.7)
**The Discrete Fourier Transform tests a finite list at set rates.**
Text: Samples: 1, 0, −1, 0. For each test, multiply across and add. / Matches for 0, 1 and 2 cycles: 0, 2, 0.
Labels: Samples / Test wave / Multiply / Add
Remember: The DFT tests a finite sample list by multiplying matched entries and adding their products.
Screen: A four-column card with sample row and interchangeable cosine test row; result tags above 0–2 cycles per record. Moves: Each test row slides in horizontally in half a screen second; matched products descend to the tally at an even pace from left to right.
Steps: Run a cursor across the grey sample row, dropping its four sampled heights into the four number columns. [Text 1] > Slide in the all-ones row; multiply to get 1, 0, −1, 0 and add to zero. > Replace the test row with 1, 0, −1, 0; move products 1, 0, 1, 0 into the tally of two. > Use 1, −1, 1, −1; move 1, 0, −1, 0 to zero, then park the three results over their rates. [Text 2] [Remember]
Data: synthetic: B four-sample cosine
Why here: The sliding test rows let students reproduce each multiply-and-add step.
Talk: The sample list stays fixed. | A second test with a shifted sine is needed when the phase is unknown. | The negative-rate results are redundant for this real input. | Next turn the match of two into a line height.

## 45. `match-to-line` topic 2, signal, 1.4 min (ends at 61.1)
**The raw match becomes a line size after scaling.**
Text: Line amplitude = 2 × 2 ÷ 4 = 1 unit.
Labels: Cycles per record / Size (units)
Remember: This interior line's amplitude accounts for sample count and both sides of the real-valued transform.
Screen: B sample dots above 0–2 cycles/record stems, 0–1 units. Moves: The sample dots advance across their positions in two screen seconds; the checked match card then travels down to the one-sided stem scale.
Steps: Move the reading cursor through the four dots, then pull their checked one-cycle tally down beside the empty result ruler. > Divide by sample count and double for this interior positive rate, moving the one-unit tag to the line. [Text 1] [Remember]
Data: synthetic: B; one-sided amplitude scaling for interior positive rate
Why here: The scale change prevents students interpreting the tally as the sinusoid's height.
Talk: Four is the number of samples. | The doubling combines the positive and negative counterparts. | At zero and at the highest even-length rate, there is no doubling.

## 46. `why-desktop` topic 2, why, 1.2 min (ends at 62.3)
**Why learn FFT? A desktop test shows how its cost grows.**
Text: A NASA abstract reports expected N log N scaling and a memory effect at 16K points on a Pentium 4. / The transform's work grows with the record size, and hardware changes how that work is timed.
Labels: 1.7 GHz Pentium 4 / 16K points / Schematic
Screen: Schematic desktop computer with a sample list streaming in and work blocks piling up behind it. No run times and no time axis. Moves: samples stream from left to right into the computer at a steady pace, and work blocks drop onto the pile; the fan of the computer spins.
Steps: The fan spins, a short list streams in and a small pile of work blocks grows. > Longer lists stream in and the pile grows; at 16K points blocks start to queue at the memory gate. [Text 1] > Blocks shuttle between memory and processor to show why hardware changes the timing; no time is shown. [Text 2]
Data: E20
Why here: The desktop result distinguishes growth in arithmetic from timing on a real computer.
Talk: The abstract does not report run times. | The memory hierarchy affected the measurement. | We use a simple count model to understand the algorithm.

## 47. `reuse-stencils` topic 2, analogy, 1.3 min (ends at 63.6)
**A repeated stencil job can reuse completed pieces.**
Labels: Even positions / Odd positions / Combine
Remember: The FFT saves work by reusing smaller calculations.
Screen: An eight-position print strip can be stamped directly or separated into even and odd slotted strips. Alignment marks show which slot belongs where; the odd strip has a reversible stencil, standing for the need for combination weights. Moves: the two short strips slide right under their cutters in one screen second, then copies of their patterns fan out into both output lanes and rejoin their marked slots.
Steps: Run a strip through the full stencil and trace the result along its eight position marks as a reference. > Draw the even and odd strips out sideways, stamp each motif once, and send copies rightward for reuse. > Flip the marked stencil where the combining lane requires it, then slide both shorter pieces into place beside the unchanged reference. [Remember]
Data: illustration
Why here: Alternating slots stand for sublists, reusable stencils for short transform results, and slot alignment and flips for the recombination weights.
Talk: We split alternating positions, not the first and second halves. | Short results feed more than one opening in the combined strip. | The flips stand for alignment weights. A real DFT combines numerical results with rotation weights.

## 48. `define-fft` topic 2, definition, 1.5 min (ends at 65.1)
**A Fast Fourier Transform computes the DFT by reusing work.**
Text: Split eight samples into two four-sample lists, then combine their transforms.
Labels: Even positions / Odd positions / Same DFT
Remember: An FFT changes the route to the result while computing the same DFT.
Screen: Eight indexed sample cards into two trays and then combined output; no invented transform values. Moves: Deal the cards downward in order at four per screen second, then fan each tray's result into output locations from left to right.
Steps: Slide cards with even positions down to the blue tray and odd positions down to the orange tray while preserving their order. > Fold each tray into a short transform and move weighted outputs into the same full set of result positions. [Text 1] [Remember]
Data: synthetic: C, radix-2 split at N=8
Why here: Students see which sub-results are computed once and then reused.
Talk: This is one common radix-2 route. | The combination weights align the smaller lists. | Other FFT algorithms handle other lengths.

## 49. `why-nist-route` topic 2, why, 1 min (ends at 66.1)
**Why compare DFT and FFT? They describe one transform.**
Text: NIST describes Cooley–Tukey FFT as an efficient implementation of the DFT. / An FFT gains efficiency by changing how it reaches the DFT result.
Labels: DFT result / Efficient route / Schematic
Screen: Schematic running wave with eight sample dots, two smaller calculation loops and one result ruler. Moves: the wave runs left to right in 3 s and drops its dots into two loops that turn clockwise, then join.
Steps: The wave runs and its dots fall alternately into the left and the right loop. > Both loops turn once, their results merge and the DFT lines rise on one ruler. [Text 1] > Repeat with the direct route as a faint ghost: many more dots travel, yet the same lines rise. [Text 2]
Data: E21
Why here: NIST's wording gives students a documented reason to keep algorithm and result distinct.
Talk: The abstract calls it an implementation. | The measured series is the input. | We will put the two routes side by side.

## 50. `same-transform` topic 2, goal, 1.4 min (ends at 67.5)
**The two routes produce the same line values.**
Text: The four samples give one line of height 1 unit in both views.
Labels: Direct DFT / FFT / Cycles per record
Remember: With the same input and conventions, direct DFT and FFT give the same transform.
Screen: B four samples at top; two computation branches to identical one-sided stems, 0–2 cycles, 0–1 units. Moves: Copies of each input travel down the two routes together; both output stems grow upward over one screen second on the same scale.
Steps: Move copies of the four input dots through the direct and grouped lanes on two paths with equal scales. > Grow the matching one-cycle stems together and slide one overlay onto the other to show agreement. [Text 1] [Remember]
Data: synthetic: B
Why here: A shared input and equal axes make equality of outputs checkable.
Talk: Both transform results contain the same phase information too. | Tiny floating-point roundoff can differ by implementation. | The engineering advantage is in the work taken to get there.

## 51. `why-operation-count` topic 2, why, 1.3 min (ends at 68.8)
**Why learn FFT cost? A report counted far less work.**
Text: At 1,024 points the report counted 1,048,576 direct operations and 20,480 FFT operations. / Knowing both count rules lets us compare the work for the same output.
Labels: Direct / FFT / Report's convention / Schematic
Screen: Two bars on one common scale, from the report's two counts, below a list of 1,024 sample dots. Moves: small work blocks pour down into both bars at the same speed; the counters above run with them.
Steps: The sample dots stream in and work blocks begin to pour into both bars. > The FFT bar stops first at 20,480 while the direct bar keeps climbing to 1,048,576, about fifty times higher. [Text 1] > A guide sweeps from the short bar to the tall one while the last blocks settle; no run time is claimed. [Text 2]
Data: E22
Why here: The exact historical comparison clarifies that the reported gain depends on the unit counted.
Talk: This 1973 report used 2 N log₂ N for the FFT. | Its count is about one fiftieth of the direct count. | The next slide uses a simpler convention.

## 52. `fast-growth` topic 2, method, 1.8 min (ends at 70.6)
**The FFT count grows more slowly as the record grows.**
Text: N is sample count. Direct: N². FFT: N log₂ N. / N = 8: 64 and 24. N = 1,024: 1,048,576 and 10,240.
Labels: Direct / FFT / Simple counts
Remember: As the list grows, a splitting algorithm reduces the arithmetic needed to compute the same transform.
Screen: Two rows of work cards, left square grid motif and right repeated split-tree motif. Moves: The square grid builds row by row while split tree branches grow out level by level, each panel finishing in two screen seconds before the N step changes.
Steps: Fill the direct grid in successive rows as branches of the reusable-subproblem tree extend level by level. [Text 1] > Grow the two eight-sample cards and expand them to the 1,024-sample counts while keeping corresponding methods aligned. [Text 2] [Remember]
Data: synthetic: C; two simple count formulas
Why here: The row change makes slower growth tangible while preserving the previous report convention.
Talk: Log₂ N counts the doubling steps to reach N in these examples. | The simple counts give about 100 times fewer at 1,024. | E22 uses 2 N log₂ N = 20,480, giving about 50 times fewer. | These are arithmetic counts, and real run times depend on implementation and hardware.

## 53. `outline-line-reading` topic 3, outline, 0.8 min (ends at 71.4)
**Read the lines**
Screen: House outline emphasises the third card's line plot.
Steps: Bring the third card and its message into focus while future cards stay pale.
Data: illustration
Why here: Set up position, height and area as different readings.
Talk: Read each axis before interpreting a line. | Keep the input record fixed when switching vertical scales. | We will use lines to answer a question about a motor.

## 54. `why-ultrasound` topic 3, why, 1.2 min (ends at 72.6)
**Why learn frequency bins? An ultrasonic capture has a fixed grid.**
Text: The digitizer example shows 8,192 bins spaced 238 Hz apart for a 4.2 ms, 16,384-sample capture. / Spacing tells how precisely the display can place a tested rate on its ruler.
Labels: Schematic / 238 Hz spacing
Screen: Schematic ultrasonic sender and receiver, a capture strip marked 4.2 ms and a frequency ruler with 238 Hz steps. No measured line heights. Moves: a short burst of rings travels from left to right in 2 s and the receiver's trace runs along the capture strip.
Steps: The sender vibrates, rings travel to the receiver and its trace starts to run. > The trace reaches the end of the 4.2 ms strip; ruler marks pop up in order and a 238 Hz bracket opens between two of them. [Text 1] > The next burst runs through while a pointer hops mark by mark along the ruler. [Text 2]
Data: E23
Why here: The documented display makes spacing a property of the record rather than the sound.
Talk: This is a manufacturer example of a 40 kHz pulse. | The displayed count follows the example's convention. | Our own one-second record gives an easier ruler to read.

## 55. `numbered-hooks` topic 3, analogy, 1.2 min (ends at 73.8)
**A row of hooks gives each tag a place to hang.**
Labels: Rate ruler / Blue tag / Orange tag
Remember: Each frequency bin names a tested position, even when its line is zero.
Screen: Evenly spaced numbered hooks along a rail; blue and orange tags wait below. Moves: A pair of tags travels vertically toward the hook rail at half the rail height per screen second.
Steps: Place all hooks along one ruler before moving any tag toward the rail. > Lift each tag to its matching hook, leaving the empty hooks visible and equally spaced. [Remember]
Data: illustration
Why here: Hooks model tested frequencies and tags model the results at those locations.
Talk: The hooks exist even if none carry a tag. | The actual transform computes values at every hook. | A component between hooks has a more complicated effect, as we will see.

## 56. `rate-bin` topic 3, definition, 1.4 min (ends at 75.2)
**A frequency bin is a tested position on the frequency ruler.**
Text: Here 1 ÷ 1 s = 1 Hz spacing. Bin 3 sits at 3 × 1 Hz = 3 Hz.
Labels: Frequency (Hz) / Bin number
Remember: Multiply bin number by the bin spacing to locate its frequency on an evenly spaced ruler.
Screen: A ruler 0–10 Hz with bin indices and a bracket below adjacent ticks. Moves: The bracket moves along the ruler in one-bin hops half a screen second apart, drawing its three matched spans from zero.
Steps: Extend the one-second bracket across the record and slide its duration tag into the denominator of the spacing calculation. > Move the spacing bracket in three successive hops from zero to bin three and attach its final frequency at the last tick. [Text 1] [Remember]
Data: synthetic: A with 1 s record; unpadded grid
Why here: Starting at zero ties bin index to a location students can read.
Talk: A bin is a coordinate for a test. | Its height is a different number. | Without padding the spacing comes from record duration.

## 57. `why-quake-size` topic 3, why, 1.1 min (ends at 76.3)
**Why learn magnitude? USGS compared earthquake frequency contributions.**
Text: USGS used Fourier amplitude and phase spectra on records from the 1979 Imperial Valley earthquake. / Line size shows which repeat rates contribute strongly to a ground-motion record.
Labels: Schematic / California / Ground-motion record
Screen: Schematic ground block with a seismometer on it, a running trace and an unnumbered frequency ruler. Not a replay of the record. Moves: the ground block shakes left and right, the instrument's pen moves with it and the trace runs from right to left.
Steps: The ground starts to shake and the pen draws the running trace. > The trace is pulled apart into slow and fast waves that keep running on their own tracks. [Text 1] > Each wave pushes up a line at its rate on the unnumbered ruler, marked schematic. [Text 2]
Data: E24
Why here: The same records support multiple views, each with a different reading.
Talk: The report studies measured ground motion. | No single peak value is used on this slide. | We next read a line height on a fully specified simulation.

## 58. `size-area-shelf` topic 3, analogy, 1.4 min (ends at 77.7)
**The size of a block can be described in several ways.**
Labels: Height / Square area / Per unit width
Remember: Line height, power and power per hertz answer different questions about the same frequencies.
Screen: Blue and orange height strips stand above separate bins. Square tiles hinge outward from their measured sides, each square is halved, and the result is squeezed into a narrower tray at constant area. Moves: markers rise over one screen second, swing out into square areas, then feed their half-areas down into density trays whose walls slide inward.
Steps: Raise the blue and orange markers at their fixed slots and stretch a ruler alongside each to compare height. > Swing each strip copy sideways into a square and fold half the shown area away before moving the remainder down. > Squeeze the two tray walls inward while the matching filled area rises, making the change in density visible. [Remember]
Data: illustration
Why here: The heights model amplitude, half the squared area models a sinusoid's mean square, and the sliding tray walls model width.
Talk: The locations of the two components stay fixed. | Squaring and halving changes the number attached to each rate. | Squeezing the trays keeps each half-area while changing its height. The actual amount of data determines the frequency interval we use.

## 59. `read-magnitude` topic 3, definition, 1.3 min (ends at 79)
**A magnitude spectrum shows the size of each frequency component.**
Text: In this one-sided amplitude view: 3 Hz → 2 units; 8 Hz → 1 unit.
Labels: Frequency (Hz) / Amplitude (units) / Slowed playback
Remember: In this amplitude-scaled view the line height is in the original signal units.
Screen: A on common colour-coded axes: 0–10 Hz, 0–2 units; save this layout for power and PSD. Moves: Component trace tips sweep right in two screen seconds and the matching colour-coded plot stems grow upward to their sizes at the end.
Steps: Draw the blue and orange waves as their component tips move across, then bring their measured crest brackets to the matching rates. > Lower the centre-to-peak brackets to the frequency ruler and grow each colour-coded stem to its corresponding height. [Text 1] [Remember]
Data: synthetic: A
Why here: Moving the brackets into the plot clarifies the meaning of the chosen line scale.
Talk: Many displays call this amplitude spectrum. | The vertical scaling convention matters. | Keep this same pair of stems in mind when we square the values.

## 60. `why-image-phase` topic 3, why, 1.3 min (ends at 80.3)
**Why learn phase? It can carry structure in an image.**
Text: In a 128-by-128 example, the authors report their 50-round reconstruction from phase looked like the original. / The starting angles can carry structure even when line sizes are set aside.
Labels: Schematic / Original / 50 iterations
Screen: Schematic picture frame built from sliding stripe patterns that form a simple letter F. This is not the paper's image or one of its intermediate results. Moves: several stripe patterns slide sideways at different speeds behind the frame.
Steps: Stripe patterns slide past each other and the frame shows only a moving blur. > The stripes slide to their right starting positions and a simple shape appears, while the reported count of 50 rounds stands beside the frame. [Text 1] > Shift the stripes again, with their strength unchanged: the shape breaks up, then returns when they slide back. [Text 2]
Data: E25
Why here: A documented reconstruction makes it harder to dismiss phase as a spare number.
Talk: The result is under conditions of their iterative study. | No intermediate image is claimed here. | Now we will see two actual simulated time traces with equal magnitude.

## 61. `rotate-shelf` topic 3, analogy, 1.2 min (ends at 81.5)
**Equal arrows can point in different directions.**
Labels: Blue solid / Blue dashed
Remember: A change of phase can move a component in time without changing its magnitude.
Screen: Equal blue hands with solid/dashed marks, beside ruled height shadows. Moves: The dashed hand rotates anticlockwise over one screen second while its projection moves continuously down to centre.
Steps: Turn both equal hands clockwise together back to the top reference, tracing their coincident height shadows on the ruled strip. > Turn the dashed hand a quarter turn and move its shadow to centre while its length stays fixed. [Remember]
Data: illustration
Why here: Arrow length stands for size and orientation for phase relative to a shared zero.
Talk: Both hands still have the same length. | Only the dashed starting direction changes. | A measured signal may contain many such components, each with its own direction.

## 62. `read-phase-spectrum` topic 3, definition, 1.6 min (ends at 83.1)
**A phase spectrum shows the starting angle of each component.**
Text: At one cycle per record, cosines starting 90° apart give different sample lists.
Labels: Same amplitude / Starting angle (°) / Sample index / Slowed playback
Remember: The phase angle can distinguish signals that have the same magnitude spectrum.
Screen: B: solid blue [1,0,−1,0] and dashed blue [0,1,0,−1] on 0–3 and ±1 axes; angle marks 0° and −90°. Moves: The dashed wheel rotates to the offset; then both traces run across their four sample positions in two screen seconds with linked leading dots.
Steps: Grow solid and dashed stems to the same amplitude at one cycle per record, keeping both tips visible. > Rotate the dashed cosine reference by minus 90 degrees and project both wave shapes to their four samples. [Text 1] > Slide the 0 and minus 90 degree tags upward from the rotating reference wheels to the shared rate, leaving the different lists readable. [Remember]
Data: synthetic: B, cosine phase convention
Why here: Same magnitude and different samples show what the angle contributes.
Talk: Zero means the reference cosine starts at its positive crest. | The dashed sine is a cosine shifted by minus 90 degrees. | An isolated line due only to noise has no useful signal phase.

## 63. `phase-weak-limit` topic 3, limits, 1.3 min (ends at 84.4)
**A noise-only line has no useful signal phase.**
Text: Read phase only where a component is credible.
Labels: Clear component / Noise-only line / Schematic
Remember: Check that the component is present before treating its angle as a timing measurement.
Screen: Schematic phase hands over a tall credible blue line and grey weak noise-only line; no numeric directions. Moves: At each schematic noise change, the grey phase hand rotates over half a screen second but the blue reference hand stays fixed.
Steps: Rotate the grey and blue reference hands into their initial positions over the two stems while keeping the amplitude heights fixed. > Change the noise realisation schematically and turn only the grey phase hand through a new arbitrary angle. [Text 1] [Remember]
Data: illustration; schematic phase instability
Why here: The animation separates a mathematically reported angle from a useful signal measurement.
Talk: A phase can be computed for nearly any nonzero result. | A noise-only line is not evidence for a meaningful delay. | The next topic changes capture settings to make interpretations more reliable.

## 64. `why-planck-power` topic 3, why, 1.2 min (ends at 85.6)
**Why learn power spectra? Planck compared fluctuation strength.**
Text: At angular scales of 90° to 6°, observations were around 10% below the best-fitting standard model. / Power describes fluctuation strength across the scales being compared.
Labels: Schematic / Angular scale (°) / Observed / Model
Screen: Schematic sky globe with light and dark patches, and an angle ruler from 90° to 6°. No hertz axis and no invented curve. Moves: the globe turns slowly, one turn in 8 s, while a round viewing window shrinks from wide to narrow patches.
Steps: The globe turns and a wide window glides over its patches at the 90° end of the ruler. > The window shrinks towards 6° and the pointer on the ruler moves with it; the observed marker sinks about 10% below the model marker. [Text 1] > The window sweeps back over broad and fine patches so that students see what a scale means. [Text 2]
Data: E26
Why here: The case shows that power can compare contributions across a scale.
Talk: The horizontal variable is angle, not hertz. | The reported difference applies to this range. | Our time-signal example puts power on a frequency axis.

## 65. `read-power-spectrum` topic 3, definition, 1.7 min (ends at 87.3)
**A power spectrum shows mean-square contribution at each frequency.**
Text: For a sinusoid of amplitude A: power = A² ÷ 2. / Blue: 2² ÷ 2 = 2. Orange: 1² ÷ 2 = 0.5. Total: 2.5 units².
Labels: Frequency (Hz) / Power (units²)
Remember: Power uses squared signal units, and the line powers here add to the record's mean square.
Screen: Resume A's magnitude stems, same 0–10 Hz positions. Vertical axis 0–2 changes quantity and units. Moves: At the fixed frequency coordinates, matching height copies rotate into squares in one screen second and half areas flow down into their stems.
Steps: Swing each marked height sideways from its fixed stem into the sides of the matching square. [Text 1] > Fold away half of each square, then slide the remaining areas down to the power stems and sum their tags beneath the axis. [Text 2] [Remember]
Data: synthetic: A, orthogonal tones over 1 s
Why here: Morphing the same plot keeps horizontal position fixed as the vertical quantity changes.
Talk: Part 4 defined power as the mean of squared samples. | For these two distinct integer-cycle tones the average cross term is zero. | Check by squaring all 64 samples and dividing their sum by 64.

## 66. `why-vibration-profile` topic 3, why, 1.1 min (ends at 88.4)
**Why learn PSD? A component test specifies vibration per hertz.**
Text: The MIL-STD-202 random-vibration procedure sets different tolerances below and above 1,000 Hz. / Power per hertz lets a test specify vibration across a band.
Labels: Test procedure / 1,000 Hz / Schematic
Screen: A schematic qualification shaker holds a component. The nearby procedure card marks the two regions divided at 1,000 Hz. Moves: A schematic qualification shaker platform moves gently up and down over two screen seconds without claiming an actual test profile.
Steps: Cycle the unscaled platform up and down while the guide's cursor moves along the empty schematic frequency ruler. > At the 1,000 Hz mark extend the two range brackets outward while the platform keeps moving without an invented vibration profile. [Text 1] > Advance the cursor into the next tolerance region and carry an unnumbered bandwidth bracket with it to connect the procedure to density. [Text 2]
Data: E7
Why here: The standard gives density a practical role in configuring a test.
Talk: This is the 2002 procedure cited here. | It describes a qualification test, not an equipment failure. | The next slide explains what per hertz means.

## 67. `read-density` topic 3, definition, 1.6 min (ends at 90)
**Power spectral density gives power per hertz.**
Text: PSD = power in a bin ÷ its width in Hz. / In 2 s, the width is 0.5 Hz. Blue: 2 ÷ 0.5 = 4 units²/Hz. Orange: 0.5 ÷ 0.5 = 1 unit²/Hz.
Labels: Frequency (Hz) / PSD (units²/Hz)
Remember: PSD height is power per hertz. Bar height times its width gives power.
Screen: A extends to 2 s at 64 samples/s. Fixed 3 and 8 Hz locations carry power bars of 2 and 0.5 units² before the move, and density bars 4 and 1 units²/Hz after. Moves: the record tip traverses the second second as the bin brackets shrink inward from 1 to 0.5 Hz; matching area rectangles rise to maintain area.
Steps: Advance the playback tip through the added second, and shrink the bin brackets to half their initial width. [Text 1] > Start with orange and move its 0.5 units² power down into the division by 0.5 Hz; do the same with blue's 2 units². > Grow the two density rectangles upward at their half-hertz widths to heights one and four, carrying the new units to their tips. [Text 2] [Remember]
Data: synthetic: A extended to 2 s at 64 samples/s, unpadded 0.5 Hz bins and one-sided scaling
Why here: Area keeps the old quantity while height changes meaning.
Talk: The two tones retain their old amplitudes and mean-square powers. | A pure tone occupies a narrower bin as the record length grows, so its peak density grows. | Expected white-noise density stays about the same as record length grows. For the size of a tone read amplitude or line power.

## 68. `three-questions` topic 3, goal, 1.4 min (ends at 91.4)
**Choose the vertical scale for the question you need to answer.**
Text: Orange, 8 Hz: 1 unit of size → 0.5 units² of power → 1 unit²/Hz of density. / Blue, 3 Hz: 2 units → 2 units² → 4 units²/Hz.
Labels: 0.5 Hz bins / Magnitude / Power / Density
Remember: The same peak location can carry different physical quantities. Read the units before comparing numbers.
Screen: Use the same 2 s A record. The two stems hold their 3 and 8 Hz positions, orange first. Moves: scale cards roll upward over half a screen second and both stems grow or shrink to the new scale while their matched unit tags travel with them.
Steps: Grow the orange stem and cycle the size, power and density cards through its fixed 8 Hz position. [Text 1] > Move the blue stem through all three heights at 3 Hz, keeping both the power tile and half-hertz width visible. [Text 2] > Slide the three question cards out side by side as the selected stems settle at their matching heights. [Remember]
Slider: Magnitude / Power / Density selector; start Magnitude and hold the frequency coordinate fixed.
Data: synthetic: A extended to 2 s, half-hertz bins
Why here: Holding rate coordinates and the input fixed makes the three different questions clear even when one pair of numbers happens to agree.
Talk: With more recorded seconds, a pure tone's power occupies a narrower bin and its density height rises. | Noise density has the same expectation at different record lengths under the white-noise model. | For tone size, choose amplitude or line power. For a broad band, use density times width.

## 69. `why-lake-bed` topic 3, why, 1.3 min (ends at 92.7)
**Why learn dominant frequency? One station recorded a two-second repeat.**
Text: In the 1985 Mexico earthquake, a former lake-bed station recorded motion dominated by a period of 2 s. / The largest peak gives a time scale to look for in the station's motion.
Labels: Schematic / One station / 2 s
Screen: Schematic soft lake-bed layer with one station on it and a running trace. No height scale; only the period of 2 s is from the source. Moves: the soft layer sways left and right once every 2 s in real time, and the station's trace runs from right to left with one wave per sway.
Steps: The soft layer starts to sway and carries the station with it. > The trace runs; a bracket catches one full sway and reads 2 s. [Text 1] > While the swaying goes on, equal brackets drop onto the next waves and show the same repeat again. [Text 2]
Data: E27
Why here: An observed dominant repeat describes one measurement without explaining all resulting damage.
Talk: Two seconds corresponds to 0.5 Hz. | This is the station in the article. | The authors discuss other factors in damage, including long duration and weak design.

## 70. `tallest-in-tray` topic 3, analogy, 1.2 min (ends at 93.9)
**A movable frame changes which tower is tallest inside it.**
Labels: Search frame / Tallest inside
Remember: Choose the band before naming its dominant frequency.
Screen: Blue tower and lower orange and purple towers; a frame can include all or only the last two. Moves: The search frame moves steadily right in one screen second; the comparison pointer travels between the eligible tower tips.
Steps: Place the frame around all three towers and lift a pointer to the top of the blue tower. > Move the frame right to exclude blue and park the pointer on orange while every tower stays the same. [Remember]
Data: illustration
Why here: Frame models the band of interest, towers model heights, and the pointer models the selected maximum.
Talk: We choose the frame first. | The tall blue tower has not shrunk. | A real search can also contain ties or noisy maxima.

## 71. `pick-dominant` topic 3, definition, 1.4 min (ends at 95.3)
**Dominant frequency is where the largest peak in the chosen band sits.**
Text: In A over 0–10 Hz, the taller peak is at 3 Hz.
Labels: Frequency (Hz) / Amplitude (units)
Remember: Report the location of the tallest eligible peak and state the band used.
Screen: A 0–10 Hz and 0–2 units, with brackets enclosing both colours. Moves: A horizontal guide falls in one screen second to the taller eligible tip, then a reading marker drops from that tip to the rate axis.
Steps: Slide the band brackets outward to zero and ten as the two stems rise into the selected range. > Sweep a comparison guide downward from the larger tip and drop the selected tip's coordinate to 3 Hz. [Text 1] [Remember]
Data: synthetic: A
Why here: The cursor moves from height to horizontal coordinate, the actual reported result.
Talk: The line height selects a peak. | Frequency is read at its foot. | If our band omitted 3 Hz, the selected rate could change.

## 72. `why-lab-motor` topic 3, why, 1.2 min (ends at 96.5)
**Why read harmonic amplitudes? Added rotor faults changed their pattern.**
Text: A laboratory rig at 1,800 rpm showed different running-speed multiples under added faults. / Reading heights at shaft-speed multiples helps compare rotor conditions.
Labels: Schematic / Laboratory rig / 1× and multiples
Screen: Rig icon, rotation card and condition tabs; no plotted amplitudes. Moves: A schematic rotor makes one clockwise turn per screen second, visibly slowed and unlinked to any invented amplitude.
Steps: Rotate the marked rotor while its displayed 1,800 rpm report badge moves into the healthy-condition lane. > Keep the rotor turning as the reported fault-condition annotations travel right to their separate cards. [Text 1] > Keep the rotor turning while three multiple-position guides grow across the separate schematic condition panels without heights. [Text 2]
Data: E28
Why here: The physical rotation aligns comparisons even as heights change across conditions.
Talk: The thesis describes a laboratory rig. | The healthy example had strong 1× and small 2×. | There is no amplitude copied into this diagram.

## 73. `motor-line-sizes` topic 3, signal, 1.4 min (ends at 97.9)
**Known shaft speed tells us where to read each harmonic amplitude.**
Text: Motor: 25, 50 and 75 Hz give 1, 0.5 and 0.2 units.
Labels: Frequency (Hz) / Amplitude (units) / 1× / 2× / 3× / Slowed playback
Remember: Use shaft speed to choose the locations and the vertical scale to read the three sizes.
Screen: M plot 0–80 Hz and 0–1 unit, blue/orange/purple; show 25 Hz shaft badge below. Moves: The shaft icon turns clockwise at one turn per screen second while stems rise at the three positions in order.
Steps: Start the shaft turn, then extend blue spacing brackets across the ruler to the second and third lines. > Move vertical guides from the three tips to their size tags without changing their frequency labels. [Text 1] [Remember]
Data: synthetic: M
Why here: This makes harmonic measurement explicitly separate from searching for tallest peaks.
Talk: We already know the shaft rate from rpm. | Read heights at its multiples even if one is weak. | For M the powers sum to 0.645 squared units.

## 74. `why-beta-band` topic 3, why, 1.3 min (ends at 99.2)
**Why learn band power? A study used it to adjust stimulation.**
Text: In one 120-minute Parkinson's experiment, beta power from 13–17 Hz guided adjustments every second. / Adding a selected band gives the controller one number to follow.
Labels: One patient / 13–17 Hz / Control input / Schematic
Screen: Schematic head outline with a running brain signal, a 13–17 Hz filter gate and a stimulator. No measured heights and no voltage curve. Moves: the wavy signal runs from left to right through the gate, one screen width in 4 s, and a small update light blinks once a second.
Steps: The mixed signal runs from the head towards the gate. > Only the 13–17 Hz part passes the gate; its strength fills one gauge that is read at each one-second blink. [Text 1] > Each reading travels to the stimulator while the signal keeps running; no size of adjustment is shown. [Text 2]
Data: E29
Why here: The selected band, rather than one line, is what drives the experiment's control input.
Talk: This was a single patient and a single experimental session. | The paper reports improved slowness relative to constant stimulation. | The teaching focus here is how a band becomes one number.

## 75. `integrate-band` topic 3, definition, 1.5 min (ends at 100.7)
**Band power is the total power in a selected frequency interval.**
Text: Flat PSD: 0.0025 units²/Hz × 40 Hz = 0.1 units².
Labels: Frequency (Hz) / PSD (units²/Hz) / Selected band
Remember: Multiply each density by its width and add those powers within the selected band.
Screen: Noise density idealised as a flat line over the positive interior of 0–100 Hz; shade a 40 Hz interior interval. Moves: A fill front sweeps left to right across the selected width in two screen seconds, building the shaded area behind it.
Steps: Lower the 40 Hz bracket onto the flat density and draw vertical edges down to zero. > Shade the bounded area and transfer height and width to the multiplication with units shown. [Text 1] [Remember]
Data: synthetic: J, ideal one-sided expected white-noise density away from endpoints
Why here: Shaded area explains the change in units and the sum for a nonflat curve.
Talk: The noise variance is 0.25 squared units. | Spread over 100 Hz it gives 0.0025 per hertz in this model. | With nonflat density, add each bin's height times its width.

## 76. `outline-capture` topic 4, outline, 0.8 min (ends at 101.5)
**Choose what to record**
Screen: Blue house panel, current card shows a sample ruler and a duration bracket.
Steps: Illuminate the capture card while keeping the earlier readout card visible.
Data: illustration
Why here: Preview the separate effects of sampling speed and recording length.
Talk: One control chooses how often we take a reading. | Another chooses how long the recorder runs. | Every change makes a different prediction for the output ruler.

## 77. `why-bat-recorder` topic 4, why, 1.2 min (ends at 102.7)
**Why learn sampling frequency? Bat surveys specify a fast recorder.**
Text: The UK woodland bat guideline sets the recorder to 384 kHz. / The recorder's rate sets how high a call frequency can be captured.
Labels: Schematic / Bat recorder / 384 kHz
Screen: Bat and recorder drawing; show settings card without a measured call or assumed reason. Moves: The schematic bat moves rightward past the recorder in two screen seconds while its wings slowly sweep down and up; no acoustic trace is drawn.
Steps: Move the bat past the recorder and sweep its wings through one diagram flap above the equipment. > Move the guide's 384 kHz setting tag out of the report card and dock it on the recorder as the bat clears the frame. [Text 1] > Keep the schematic wings moving past the recorder as the rate-based capture-range bracket grows upward, without assigning a call frequency. [Text 2]
Data: E31
Why here: A specified instrument choice gives the Part 2 recall a concrete purpose.
Talk: The guideline gives the 384 kHz setting without explaining it on the page. | The rate-to-range link is our Part 2 interpretation. Half of 384 kHz gives a boundary of 192 kHz. | No recorded bat call is reconstructed.

## 78. `photo-shutter` topic 4, analogy, 1.2 min (ends at 103.9)
**A faster shutter catches more positions in the same second.**
Labels: One second / Slow shutter / Fast shutter
Remember: A higher sampling frequency means more readings during the same time interval.
Screen: Silent rotating marker with two shutters covering the same timed strip. Moves: The marker rotates clockwise once over two screen seconds. The denser shutter flashes more times in that same sweep; each flash freezes one mark.
Steps: Open the strip at zero and advance both shutters through the same end mark at one second. > Finish the marker turn and let the two developing strips slide down together so their equal durations and unequal sample counts line up. [Remember]
Data: illustration
Why here: The shutter is the sampler, photos are samples, and strip length is elapsed capture time.
Talk: We keep the observation time fixed. | The fast shutter takes more readings. | The photos stand for individual measurements, and the actual sensor may measure just one coordinate.

## 79. `sampling-rate` topic 4, definition, 1.1 min (ends at 105)
**Sampling frequency is the number of readings taken per second.**
Text: 100 samples ÷ 1 s = 100 samples/s.
Labels: Time (s) / Sample dots / Slowed playback
Remember: Samples per second are a recorder setting, while the total number of samples also depends on duration.
Screen: One-second ruler over a row of 100 grouped sample dots, one group outlined. Moves: An acquisition cursor runs left to right across the one-second record in three screen seconds, printing the dots at uniform intervals.
Steps: Fill the sample row at equal time intervals while the capture bracket remains anchored over one second. > Move the total count and bracket length into the division and put the result on the recorder. [Text 1] [Remember]
Data: synthetic: E/I/M alias example rate
Why here: The first recall distinguishes sample count from a count rate.
Talk: A rate needs a time denominator. | The second here counts acquisition time. | Pause before introducing what that rate lets us see.

## 80. `nyquist-recall` topic 4, definition, 1.2 min (ends at 106.2)
**The Nyquist frequency is half the sampling frequency.**
Text: 100 samples/s ÷ 2 = 50 Hz. / This is the upper boundary for representing frequencies without ambiguity under uniform sampling.
Labels: Frequency (Hz) / Range edge
Remember: Sampling frequency sets the upper edge of the frequency ruler.
Screen: A turning wheel, its running wave with sample dots, and a frequency ruler 0–100 Hz with the range up to 50 Hz shaded. Moves: the wheel speeds up and its wave runs faster from right to left, while sample dots keep dropping at 100 per second (slowed playback).
Steps: The wheel turns slowly and many dots land on every cycle of the running wave. > The wheel speeds up and the pointer climbs the ruler; 100 slides into the division and gives 50 Hz. [Text 1] > At 50 Hz only two dots are left for each cycle; the pointer and the shaded range stop there while the wheel keeps turning. [Text 2] [Remember]
Data: synthetic: alias recall, 100 samples/s
Why here: The extent of the axis becomes a different property from its grid spacing.
Talk: Part 2 used this boundary to avoid ambiguity. | Keep desired content below the boundary in practice. | The exact boundary is phase-sensitive.

## 81. `aliasing-recall` topic 4, definition, 1.2 min (ends at 107.4)
**Aliasing makes a frequency appear at another rate after sampling.**
Text: 70 Hz sampled at 100 samples/s appears at 30 Hz.
Labels: Time (s) / Same samples / 70 Hz / 30 Hz / Slowed playback
Remember: Two continuous inputs can share the same samples when a frequency lies beyond the usable range.
Screen: Blue solid 70 Hz cosine and dashed blue 30 Hz cosine on a short crop of the 1 s record with shared dots. Moves: Both curve tips travel left to right across the same small time crop in three screen seconds; sample dots are stamped only at the aligned ticks.
Steps: Run the fast-path tip across the crop and flash a shutter each time a shared blue sample dot is printed. > Draw the dashed slower path through the same dots and mark its 30 Hz result on the rate ruler. [Text 1] [Remember]
Data: synthetic: M alias recall, 100 − 70 = 30 Hz
Why here: One overlay recalls the information loss without redoing Part 2.
Talk: These two cosines agree at the sample times. | The 70 Hz curve is above the 50 Hz boundary. | More transform points cannot tell those sampled curves apart.

## 82. `why-bearing-length` topic 4, why, 1.2 min (ends at 108.6)
**Why count samples? A bearing study varied the input length.**
Text: With added noise, the laboratory compared 1,024, 2,048 and 4,096 points. Accuracy improved with more samples. / Sample count changes how much measured input the method can use.
Labels: Lab study / Added noise / Schematic
Screen: Schematic rolling bearing with a sensor, a running noisy trace and three capture brackets marked 1,024, 2,048 and 4,096. No accuracy values. Moves: the inner ring turns clockwise once in 2 s, the balls roll round it, and the sensor's trace runs from right to left.
Steps: The bearing turns, its balls roll and the noisy trace runs out of the sensor. > The capture bracket widens from 1,024 to 2,048 to 4,096 points and more ball passes fit inside it each time. [Text 1] > Each captured piece runs into the method while the bearing keeps turning; the longest one brings most repeats. [Text 2]
Data: E32
Why here: The study raises the choice of how to collect more samples.
Talk: The study compared three lengths. | At a fixed sampling rate more samples also mean more time. | A faster recorder over the same time is a different experiment.

## 83. `count-the-dots` topic 4, method, 1.4 min (ends at 110)
**Sample count joins the rate and the duration.**
Text: N = sampling frequency × duration. / 100 samples/s × 2 s = 200 samples.
Labels: Count N / Sampling frequency / Duration
Remember: A larger N can come from faster sampling or a longer measurement.
Screen: Two adjacent one-second strips with 100 dots each, joined above count tray. Moves: A cursor travels one strip width each screen second, leaving dots along the ruler at a fixed spacing and driving the running count.
Steps: Show one filled strip and extend the same-rate capture to the right by a second strip. [Text 1] > Join both strips under the count brace and move their combined total to the N result card. [Text 2] [Remember]
Data: synthetic: checked M/H-style acquisition arithmetic in draft_values.py
Why here: The aligned strips make the meaning of the product explicit.
Talk: N is a count. | Two seconds at this rate doubles the count. | We can also increase N by making samples closer instead of recording for longer.

## 84. `why-athlete-record` topic 4, why, 1.3 min (ends at 111.3)
**Why learn record duration? Slow heart-rate power needed more time.**
Text: In the athlete study, RMSSD stayed reliable at 2 minutes. Low-band and total power needed 4 minutes. / A longer record gives slow changes more time to repeat.
Labels: 2 minutes / 4 minutes / Schematic
Screen: Schematic runner with a beating heart, a trace of the time between beats and a ruler marked 2 and 4 minutes. No heights. Moves: the heart beats, each beat adds a dot to the running trace, and the dots rise and fall slowly. Playback is speeded up.
Steps: The heart beats and dots enter the trace one by one. > The trace passes 2 minutes and then 4 minutes; each reported result drops under its mark as the trace passes. [Text 1] > Slow waves become visible in the running dots, and more of them fit before the 4-minute mark than before the 2-minute mark. [Text 2]
Data: E33
Why here: A time statistic and slow spectral power depend differently on observation length.
Talk: Here short means two minutes relative to four. | The low band in the report is 0.04–0.15 Hz. | The reported duration requirement belongs to this study.

## 85. `stretch-time-bracket` topic 4, method, 1.4 min (ends at 112.7)
**Recording longer adds cycles while the sampling rate stays fixed.**
Text: At 100 samples/s, 1 s gives 100 samples and 2 s gives 200 samples.
Labels: Time (s) / Reading (units)
Remember: Longer duration at the same sampling rate leaves the upper limit unchanged.
Screen: E 10 Hz sinusoid on 0–2 s, −1 to 1 units with first second initially active. Moves: The sample cursor moves right at one recorded second per screen second; the signal itself draws at the cursor and the dot spacing is fixed.
Steps: Draw the first second of evenly spaced dots and attach the count to its endpoint. > Advance the cursor through another second at the same dot spacing, drawing the new cycles and increasing the displayed total. [Text 1] [Remember]
Data: synthetic: E sinusoid extended to 2 s; draft_values.py
Why here: Keeping dot spacing fixed separates capture length from a faster acquisition.
Talk: The successive sample spacing is unchanged. | The time bracket length doubles. | Watch what that does to the distance between tested frequencies.

## 86. `why-giant-star` topic 4, why, 1.3 min (ends at 114)
**Why learn resolution? Split lines reveal how red giants rotate.**
Text: Kepler light curves showed close groups of lines. Models imply cores rotating at least ten times as fast as the surface. / Close lines must be distinguishable before their separation can support an estimate.
Labels: Schematic / Observed splitting / Model inference
Screen: Schematic cut-open red giant with a small core inside a large surface, a running light curve and one group of close lines. No frequencies. Moves: the core turns ten times while the surface turns once in 10 s; the star's brightness flickers and its light curve runs from right to left.
Steps: The star flickers and its light curve runs towards the telescope. > Close lines rise from the curve as one blurred bump that splits; the cut-open star shows the core turning ten times as fast as the surface, labelled model. [Text 1] > The lines slide together until they merge and then apart again, while core and surface keep turning. [Text 2]
Data: E34
Why here: The case gives close lines a physical consequence while keeping the inference separate.
Talk: Kepler measured changes in starlight. | The splitting is observed and the rotation ratio uses models. | The passage supplies no required observation duration.

## 87. `nearby-addresses` topic 4, analogy, 1.2 min (ends at 115.2)
**A finer map can separate two nearby addresses.**
Labels: Same street / Coarse map / Fine map
Remember: Longer observation can improve frequency resolution for close components.
Screen: Two blue/orange storefronts share a coarse map cell on one panel and have separate positions on a finer map. Moves: A coarse sheet scrolls right across the shops in one screen second; the fine sheet follows along the same path and resolves their two marks.
Steps: Scroll the coarse map over the two shops and stop with both signs showing within the same named cell. > Scroll the finer map into the same position and slide its two separate address tags beneath the unchanged shops. [Remember]
Data: illustration
Why here: Stores are true rates, map grid represents spacing, and separable addresses model distinguishable components.
Talk: A finer plotting grid alone is not always enough. | The next scene takes a longer observation to sharpen the peaks. | Real peaks are not point-like storefronts.

## 88. `resolution-ruler` topic 4, definition, 1.5 min (ends at 116.7)
**Frequency resolution tells how closely spaced tones we can distinguish.**
Text: Basic frequency spacing = 1 ÷ record duration. At 4 s: 1 ÷ 4 s = 0.25 Hz.
Labels: Record length / Bin spacing
Remember: Longer records give finer basic spacing, and actual peak separation also depends on the signal and processing.
Screen: A four-second ruler above two transformed rulers, one marked at 1 Hz and one at quarter-Hz steps. Moves: The duration bracket extends rightward over two screen seconds and the divider slides its new result into the tighter frequency ruler.
Steps: Extend the bracket from one to four seconds while the original frequency ticks stay on the comparison ruler. > Move the new duration into the denominator and fit the smaller bracket between adjacent ticks. [Text 1] [Remember]
Data: synthetic: H grid
Why here: The reciprocal links time and spacing without claiming an exact separability threshold.
Talk: This is the basic unpadded bin spacing. | Window shape, noise and relative amplitudes also affect practical separability. | One-second records with different sampling rates keep the same basic spacing.

## 89. `rate-versus-length` topic 4, goal, 2.2 min (ends at 118.9)
**Faster sampling widens the range. Longer capture sharpens the detail.**
Text: At 100 or 200 samples/s for 1 s, spacing stays 1 Hz. / At 100 samples/s for 4 s, spacing becomes 0.25 Hz.
Labels: Frequency (Hz) / Range edge / Bin spacing / Sample count / Slowed playback
Remember: Sample rate sets range. Recorded duration sets unpadded bin spacing.
Screen: Two control cards over separate rulers for visible range and spacing, with duration strip beneath. Moves: Dots run left to right at a fixed display sweep per recorded second; doubling rate adds dot stamps, and extending duration lets the same cursor run for longer.
Steps: Run the first second of dots past the capture cursor and grow the 50 Hz ruler behind the range marker with 1 Hz steps. > Switch to 200 at one second, lengthen the ruler to 100 Hz and leave all shared ticks fixed. [Text 1] > Return to 100 and extend capture to four seconds, holding the 50 Hz extent while subdividing the ticks. [Text 2] [Remember]
Slider: Sampling rate switch 100/200, starts 100. Duration switch 1/4 s, starts 1. Update count and both rulers.
Data: synthetic: acquisition arithmetic, draft_values.py
Why here: Two separate controls expose the otherwise easy-to-miss distinction.
Talk: The same-second setting collects more dots without more elapsed time. | Hold the rate fixed for the longer comparison. | N equals rate times duration in all states.

## 90. `separate-ten-eleven` topic 4, signal, 1.7 min (ends at 120.6)
**More recorded seconds separate 10 and 11 Hz.**
Text: At 0.5 s the two tones form one peak. At 2 s two appear. At 4 s they are clear.
Labels: Frequency (Hz) / Amplitude (units) / Slowed playback
Remember: Collecting more real data can narrow peaks enough to distinguish close tones.
Screen: Three aligned H panels for 0.5, 2 and 4 s. Show 100 samples/s rectangular records, identical 8–13 Hz and 0–1.5 units axes, and dense guides separate from actual grid dots. Moves: In each comparison panel the two component tips travel left to right across a small time inset, then the matching peak outline rises from the baseline. Each pass takes two screen seconds.
Steps: Trace the half-second record to its boundary and draw the corresponding single guide with its actual grid points. > Trace the two-second then four-second records independently, growing their own peaks from their matching data as more of the trace becomes available. [Text 1] [Remember]
Slider: Duration tabs 0.5/2/4 s, start 0.5 s. Highlight a panel and keep the others available after their reveal.
Data: synthetic: H, dense plotting guide calculated from each finite record
Why here: A fixed horizontal range makes the improved separation visible.
Talk: The guide lets us see the peak shape between sampled outputs. | Longer data changed the shape of the peaks themselves. | This will matter when we compare a plotting grid made finer with zeros.

## 91. `why-open-gravity` topic 4, why, 1.1 min (ends at 121.7)
**Why learn leakage? An open-data guide warns of spreading.**
Text: The gravitational-wave data guide says spectral leakage appears when the FFT is taken without a window. / Spreading can put strength in bins away from its true frequency.
Labels: Schematic / Open-data guide
Screen: Schematic noisy trace with a square cut-out frame and an unnumbered frequency ruler. No detector data. Moves: the noisy trace runs from right to left and the frame cuts out one piece every 3 s.
Steps: The trace runs and the frame closes around one piece with two hard edges. > The piece drops into the FFT; one line rises and its neighbours rise with it. [Text 1] > The next piece is cut and strength flows sideways from the main line into the nearby bins again. [Text 2]
Data: E35
Why here: A real guide names the problem before the class sees its mechanism.
Talk: The raw data are dominated by low-frequency noise. | The guide gives documented processing practice. | No lost detection is claimed.

## 92. `between-trays` topic 4, analogy, 1.3 min (ends at 123)
**A marker between tray centres leaves a wider print.**
Labels: Test centres / Blue stamp
Remember: Spectral leakage is the spread of a component across nearby tested frequencies.
Screen: Fixed rail with adjacent trays, one soft solid pigment stamp; show darker marks near the centre. Moves: Raise and lower the stamp vertically in one screen second per print, with a horizontal half-tray shift between prints.
Steps: Press the blue stamp down at the first centre and lift it vertically to leave the compact print as a reference. > Move the stamp halfway toward the neighbouring centre and press so the strongest marks sit near both centres. > Lift the stamp away and trace sideways across the faint adjacent marks, letting the whole row show where the colour spread. [Remember]
Data: illustration
Why here: Tray centres model test frequencies, position models true tone rate, and traces model nearby matches.
Talk: The stamp is an analogy for a spread pattern. | Weight in nearby trays does not mean the original signal has extra tones. | Line heights do not conserve a sum of physical pigment.

## 93. `off-grid-leakage` topic 4, definition, 1.6 min (ends at 124.6)
**Spectral leakage spreads a tone across bins of a finite record.**
Text: 10 Hz gives 1.00 at bin 10. At 10.5 Hz: bins 9–12 read 0.23, 0.65, 0.62, 0.20.
Labels: Frequency (Hz) / Amplitude (units) / True tone / Slowed playback
Remember: An off-grid tone can make several nonzero lines even when only one component is present.
Screen: E, 1 s at 100 samples/s, plot 6–16 Hz and 0–1 unit; fixed grid and true-tone cursor. Moves: The time-trace tip sweeps right over three screen seconds; switching the true-rate marker causes neighbouring stems to adjust on the same update.
Steps: Trace the 10 Hz record left to right and grow its one nonzero stem while the true tone marker stays aligned to the 10 Hz tick. > Slide the marker to 10.5 Hz, grow the neighbouring stems to their computed values and retain the 10 Hz outline. [Text 1] [Remember]
Slider: Tone switch 10/10.5 Hz, start 10; fixed scales.
Data: synthetic: E, untapered sine examples
Why here: The marker stays single while several test outputs grow, so spreading is visibly different from adding tones.
Talk: A finite observation cuts the wave at the record edges. | At an aligned rate the matches to other grid points cancel here. | The signal's power has not vanished, even though the tallest line is lower.

## 94. `why-mri-interpolation` topic 4, why, 1.2 min (ends at 125.8)
**Why learn zero-padding's limit? A smoother image can lack detail.**
Text: An MRI tutorial zero-fills 32 × 32 data to 1,024 × 1,024. The picture is smoother without recovering detail. / Finer grid points can smooth a picture while the original information stays fixed.
Labels: Tutorial / Schematic / Smoother display
Screen: Coarse and fine schematic pixel grids of equal extent with a detail card between them. Moves: A finer lattice progressively slides right over the unchanged schematic object in three screen seconds; no new detail object moves into view.
Steps: Move the coarse grid over the stationary object, carrying the original array-size label at the grid's lower corner. > Slide a dense lattice across the same object and keep its unchanged shape visible as the tutorial's expanded size tag comes into place. [Text 1] > Continue sliding the dense lattice right and trace the unchanged object boundary as the revealed grid becomes finer. [Text 2]
Data: E36
Why here: The analogy across domains gives students a reason to distinguish interpolation from fresh data.
Talk: The tutorial works in two dimensions. | Smoother pixels cannot recover omitted information. | The same issue occurs when we sample a one-dimensional spectral curve more densely.

## 95. `more-ruler-ticks` topic 4, analogy, 1.1 min (ends at 126.9)
**More ruler marks can locate a hilltop more closely.**
Labels: Same hill / Coarse marks / Fine marks
Remember: Zero-padding gives more plotted values on the same underlying curve.
Screen: A cutout hill over two interchangeable ruler strips. Moves: The ruler strips scroll from left to right in two screen seconds; a vertical pointer drops from the unchanged hilltop after each locks in place.
Steps: Slide the coarse ruler under the hill and drop two reference pins at the marks either side of the summit. > Slide a finely divided ruler underneath the same cutout and highlight the mark matching the summit. [Remember]
Data: illustration
Why here: The unchanged hill is the finite-record spectral curve; marks are output evaluations.
Talk: The hill's width stays the same. | More marks help label its summit. | The next picture shows how extra zeros change the marks of the transform.

## 96. `zero-pad-peak` topic 4, definition, 1.6 min (ends at 128.5)
**Zero-padding appends zeros before taking the DFT.**
Text: Pad one second to a four-second transform length. A new point reads 1.00 at 10.5 Hz.
Labels: Frequency (Hz) / Amplitude (units) / Measured samples / Appended zeros
Remember: Padding can locate the top of an existing peak without making the peak narrower.
Screen: I, 0–4 s inset; spectrum 9–12 Hz and 0–1 unit over one fixed curve. Moves: The time-record tip runs right over two screen seconds, stamps zero dots beyond the original endpoint and feeds new output markers onto the fixed spectral guide.
Steps: Run the record tip through the blue 100 samples and slide the integer-hertz markers onto their positions on the fixed curve. > Continue the sample cursor past the last measurement, dropping grey zero dots until 400 points have passed, then slide the extra rate markers onto the same curve. [Text 1] [Remember]
Data: synthetic: I, normalise by original record length
Why here: The new high reading is located without shrinking the band beneath it.
Talk: No extra signal was measured. | Keep amplitude scaling tied to the original samples. | The peak width stays exactly the same because the underlying finite record stays the same.

## 97. `padding-cannot-separate` topic 4, limits, 1.4 min (ends at 129.9)
**Padding the half-second record leaves one peak.**
Text: The tones are 10 and 11 Hz in both views.
Labels: Original grid / Denser padded grid / Frequency (Hz)
Remember: A denser plotting grid cannot resolve frequencies that the captured record leaves merged.
Screen: Side-by-side H half-second plots from 8–13 Hz with the same dense guide; 0–1.5 units. Moves: The right-hand cursor traverses the same peak shape in two screen seconds, dropping more points as it crosses the unchanged curve.
Steps: Slide the two plots into alignment and run the point cursor along the left ruler to plant the original half-second test dots. > Fill the right plot with denser points and carry the single-peak outline unchanged across the pair. [Text 1] [Remember]
Data: synthetic: H, same 0.5 s rectangular record and padded guide
Why here: The comparison closes the loophole that a more accurate peak location might imply two resolved tones.
Talk: Both displays use exactly the same measurements. | A longer observed record would change the guide itself. | Extra zeros only change where we evaluate that guide.

## 98. `why-pulsar` topic 4, why, 1.3 min (ends at 131.2)
**Why learn about measurement noise? A pulsar search had to test peaks.**
Text: Arecibo data yielded a pulsar at 40.8 rotations per second. The search judged how unlikely peaks were in noise. / A candidate peak needs to stand out against background fluctuations.
Labels: Arecibo / 40.8 rotations/s / Schematic
Screen: Schematic pulsar with two beams, a radio dish and a noisy running trace. No measured spectrum. Moves: the star spins and its beams sweep round like a lighthouse, slowed to one turn in 2 s; each sweep over the dish sends a weak pulse into the trace.
Steps: The star spins, a beam sweeps over the dish and a weak pulse enters the noisy trace. > Pulses add up turn after turn into one schematic peak above the noise; the reported 40.8 rotations per second stands beside the spinning star. [Text 1] > Random noise peaks jump up and vanish along the ruler while the pulsar's peak stays in its place. [Text 2]
Data: E37
Why here: Noise affects how credible a peak is, even in a large computing project.
Talk: The observations were recorded in February 2007. | The volunteer discovery was on 11 July 2010. | The search could combine as many as 16 harmonics.

## 99. `coherent-claps` topic 4, analogy, 1.2 min (ends at 132.4)
**Claps in step add up in the same count.**
Labels: In step / Uncoordinated
Remember: A steady tone adds coherently while random contributions are scattered among tested rates.
Screen: Silent animation of blue timed stamps and grey scattered stamps over a tally rail. Moves: Blue and grey marks fall toward the count rail two waves per screen second; blue lands on one position while grey lands on several.
Steps: Send blue stamps into the same marked phase position on each pass and line up their marks. > Let grey marks land across different positions while the blue stack continues growing in one place. [Remember]
Data: illustration
Why here: Aligned stamps model the steady tone's matched contribution and scattered stamps model random noise.
Talk: The blue stamps agree with their test rhythm. | Noise can still make a tall pile by chance. | Real noise can be correlated, so longer is not a cure for every type.

## 100. `noise-floor` topic 4, definition, 1.5 min (ends at 133.9)
**The noise floor describes typical background height in a spectrum.**
Text: In the 1 s example, the typical other line is about 0.05 units.
Labels: Frequency (Hz) / Amplitude (units) / Typical background / Slowed playback
Remember: A noise floor describes typical background; isolated noise peaks can lie above it.
Screen: J 1 s frequency plot, 0–100 Hz and 0–0.22 units, blue 25 Hz and grey others. Moves: The grey and blue trace tip crosses the sample inset in two screen seconds as the spectrum fills; the median guide then sweeps horizontally.
Steps: Run the sample tip across the time inset and grow the grey and blue lines from their corresponding frequencies. > Sort a side copy of the grey heights, mark the median and move its guide back across the plot. [Text 1] [Remember]
Data: synthetic: J, median of non-tone interior lines
Why here: The median makes typical distinct from a particular tall spurious line.
Talk: Other definitions of floor depend on display and instrument. | This median is our simple reference. | It has amplitude units here.

## 101. `part-four-power-ratio` topic 4, method, 1.4 min (ends at 135.3)
**SNR compares total signal power with total noise power.**
Text: Here 0.02 ÷ 0.25 = 0.08, about −11 dB. / Part 4 reference: a power ratio of 10 gives 10 dB.
Labels: 25 Hz tone / Noise / Power ratio
Remember: A narrow tone can stand out in frequency even when its power is below the total noise power.
Screen: Separate clean blue tone and grey noise power tiles, numerical values in squared units, next to a small ratio-to-decibel scale. Moves: Blue and grey power tiles travel vertically into the quotient over one screen second, and the ratio cursor slides left along the decibel ruler.
Steps: Move the simulated blue tone mean-square tile and expected grey noise variance tile into numerator and denominator of the ratio card. > Move the 0.08 value along the ratio scale and drop its decibel label directly beneath the stop. [Text 1] > Slide the Part 4 reference down to its place on the same scale and keep the original marker fixed. [Text 2] [Remember]
Data: synthetic: J designed amplitude 0.2 and noise SD 0.5, expected powers in draft_values.py
Why here: Part 4's ratio gives the overall competition a clear scale before students compare individual frequency lines.
Talk: We know the clean tone and noise model because this is a simulation. | The tone power is amplitude squared divided by two. The noise power in this zero-mean model is variance. | A negative SNR in dB means the noise has higher total power. A tone can still have a noticeable line.

## 102. `noise-record-length` topic 4, signal, 2.1 min (ends at 137.4)
**A longer record can make a steady tone stand out from noise.**
Text: Tone / largest other / typical. 1 s: 0.15 / 0.14 / 0.05. / 4 s: 0.20 / 0.09 / 0.03. 16 s: 0.19 / 0.05 / 0.015.
Labels: Frequency (Hz) / Amplitude (units) / 25 Hz / Slowed playback
Remember: Here longer capture lowered background lines and made the steady tone clearer.
Screen: J, seed 42, 200 samples/s, grey noise SD 0.5, blue true tone 0.2, fixed 0–100 Hz and 0–0.22 units. Moves: At each duration the leading sample dot runs right for three screen seconds, with final stems growing into place when its recorded interval ends.
Steps: Draw the first second with the moving sample tip, then raise the blue and grey lines and sweep a median guide across them. [Text 1] > Run first four and then sixteen seconds of the seeded record at the slower display pace; redraw each new set of lines on the same frequency and height scales. [Text 2] [Remember]
Slider: Duration switch 1/4/16 s, start 1; use same initial samples from the seeded record.
Data: synthetic: J; one-sided amplitude, seeded nested records
Why here: Students see three summary quantities change while the injected tone stays fixed.
Talk: The underlying tone amplitude is constant. | Part 4's power-ratio ladder still applies: ratio 10 gives 10 dB. | This display compares amplitude per bin, while the noise density in 6.3 used squared units per hertz.

## 103. `outline-taper` topic 5, outline, 0.8 min (ends at 138.2)
**Soften the record edges**
Screen: Blue panel and taper card marked current, with preceding topics at full opacity.
Steps: Reveal the taper card with the drawing of a record fading at both ends.
Data: illustration
Why here: Start with why edge weights change both what is visible and what is separable.
Talk: We will keep the same recorded samples. | We multiply them by different weight shapes. | Then we compare what happens to both distant and nearby lines.

## 104. `why-hard-cut` topic 5, why, 1.2 min (ends at 139.4)
**Why learn a rectangular window? A hard cut can leave a false stripe.**
Text: An MRI study reproduced a spinal-cord stripe by truncating spatial-frequency data. / An abrupt cutoff can create structure that was absent in the object.
Labels: Schematic / Truncated data / Artifact
Screen: A diagram of finite spatial-frequency data feeding a test-object image with an annotated schematic stripe. Moves: A measured-data diagram strip translates left to right into a sharp crop in two screen seconds; the schematic image fills across from left to right.
Steps: Feed the spatial-frequency strip under the square cutoff mask and let only its retained portion enter the reconstruction block. > Sweep the schematic image into view column by column and attach the stripe artifact annotation as the column crosses it. [Text 1] > Repeat the schematic reconstruction sweep while tracing the hard cutoff input edge up to the stripe location. [Text 2]
Data: E38
Why here: The image example gives an abrupt cut a visible consequence without claiming an identical time acquisition.
Talk: It can resemble a syrinx on the image. | The abstract reports a calculation and test-object reproduction. | Our analogy to a hard time cut is the course's link.

## 105. `shade-the-strip` topic 5, analogy, 1.5 min (ends at 140.9)
**A soft stencil makes the ends of a strip count less.**
Labels: Printed strip / Opacity stencil / Result
Remember: A window softens an edge by weighting existing samples, at the cost of using the ends less.
Screen: A striped blue paper strip underneath a transparent stencil whose opacity falls to zero at the ends. Moves: The stencil descends over two screen seconds and stripes progressively change intensity under their local weights, without sliding sideways.
Steps: Slide the coloured paper strip below the raised stencil, making both edges and the centre visible as it comes to rest. > Lower the fade stencil onto the same strip and lighten each stripe according to the local stencil weight. > Lift a dashed copy of each original edge stripe upward beside its faint weighted stripe; leave the full-strength centre stripe aligned. [Remember]
Data: illustration
Why here: Strip models samples, opacity models multiplying weights and the result models the tapered record.
Talk: The positive weight scales every local stripe without moving it. | The stencil reduces the contribution of the ends. | In an actual transform, this can widen a peak. Paper does not give us that second picture.

## 106. `window-function` topic 5, definition, 1.5 min (ends at 142.4)
**A window function assigns a weight to each sample.**
Text: Weighted sample = sample × weight. At an edge: 1 × 0 = 0.
Labels: Original sample / Weight / Weighted sample
Remember: Apply each weight at its matching time before computing the transform.
Screen: Three aligned rows for one running record: samples, weights and weighted samples. The weight row falls towards zero at both ends. Moves: a wave runs from left to right in 3 s and passes through the weight curve; the weighted wave leaves below it at the same time positions.
Steps: The wave runs through the first row and leaves its sample dots in place. > The weight curve comes down on the dots; at the edge the sample 1 meets the weight 0 and shrinks to 0. [Text 1] > The wave runs again and the three rows draw together, so that small ends and a full middle appear live. [Remember]
Data: synthetic: exact zero and unit weights, draft_values.py
Why here: The aligned product makes clear that multiplication affects sample size rather than sample timing.
Talk: Weights can be near one in the middle. | A tapered weight is smaller near the edges. | A rectangular weight also fits the definition.

## 107. `rectangular-weight` topic 5, definition, 1.3 min (ends at 143.7)
**A rectangular window gives every retained sample weight one.**
Text: Inside the record: 1 × sample = sample.
Labels: Time (s) / Weight / Cut edges / Slowed playback
Remember: The rectangular window retains the full contribution of every measured sample and cuts off abruptly outside.
Screen: Weight strip over 0–1 s with value one inside; E samples underneath, original and weighted paths coincide inside. Moves: The multiplication cursor advances from sample to sample at a uniform pace across the one-second strip in three screen seconds.
Steps: Drop the flat weight strip onto the sample times and draw vertical edges at the two record limits. > Pass each sample unchanged through the multiply panel and stop the result at the same two edges. [Text 1] [Remember]
Data: synthetic: E, rectangular weights
Why here: Students see that taking a finite record already applies a weighting choice.
Talk: All kept samples contribute equally. | The cut still creates a sudden change at the edges. | This is our baseline for comparing a soft taper.

## 108. `why-sanctuary` topic 5, why, 1.2 min (ends at 144.9)
**Why learn Hann? A marine sound dataset used this taper.**
Text: NOAA and the US Navy used a 48,000-sample Hann window with 1 Hz frequency spacing. / The taper is part of the processing setup for reading this sound record.
Labels: Marine sanctuary / Processing history / Schematic
Screen: Schematic sea with a hydrophone on a cable, the running sound trace and a Hann-shaped curve. No measured sound. Moves: the waves roll, the hydrophone bobs up and down, and its trace runs from right to left.
Steps: Sound rings reach the bobbing hydrophone and its trace runs. > A 48,000-sample piece passes under the Hann curve, its ends are squeezed to zero, and ruler marks appear 1 Hz apart. [Text 1] > The next piece slides under the same curve while the sea keeps moving. [Text 2]
Data: E39
Why here: A documented processing choice makes the named taper worth recognising.
Talk: This is a processing record for a particular dataset. | It states the Hann window settings. | The page does not establish a motivation for those settings.

## 109. `hann-weights` topic 5, definition, 1.5 min (ends at 146.4)
**The Hann window fades from near zero at the ends.**
Text: Weight = 0.5 − 0.5 × cosine of position around one turn. / At the start: 0.5 − 0.5 × 1 = 0.
Labels: Record position / Weight
Remember: Hann gives most weight near the middle and fades the record edges.
Screen: Periodic Hann shape over a full turn, weights 0–1, with last real sample before the 360° boundary. Moves: A moving dot traces the sampled cosine from left to right in three screen seconds and the transformed weight point runs underneath at the same pace.
Steps: Show a position cursor passing through one cosine turn along the finite record. > Take the start cosine value into the weight formula and return zero to the weight axis, then sweep the rest of the curve. [Text 1] [Text 2] [Remember]
Data: synthetic: periodic Hann convention from E
Why here: The start calculation identifies the edge action while the whole curve shows the other weights.
Talk: The middle weight is one. | The periodic convention samples the curve before the right boundary. | Multiplying these weights into the record reduces edge contributions.

## 110. `why-speech-standard` topic 5, why, 1.2 min (ends at 147.6)
**Why learn Hamming? A speech standard gives its exact weights.**
Text: The 2003 European speech front-end standard applies Hamming weights to 25 ms frames at 8 and 16 kHz. / Fixed weights make the operation reproducible for each input frame.
Labels: 25 ms speech frame / Hamming weights / Schematic
Screen: Schematic speaking mouth, a running speech wave, a 25 ms frame and a Hamming curve. No recorded clip. Moves: the mouth opens and closes, and the speech wave runs from right to left through the frame, strongly slowed.
Steps: The mouth moves and the speech wave runs towards the frame. > The frame catches 25 ms, the Hamming curve comes down and shrinks its ends. [Text 1] > The wave runs on, the next frame is caught and gets exactly the same weights. [Text 2]
Data: E40
Why here: A published method shows that the taper can be specified as part of an interface.
Talk: This is one standard from 2003. | Both sampling rates use the stated frame duration. | We will compare the formula's edge weight with Hann.

## 111. `hamming-weights` topic 5, definition, 1.5 min (ends at 149.1)
**The Hamming window leaves a small weight at the ends.**
Text: Weight = 0.54 − 0.46 × cosine of position around one turn. / At the start: 0.54 − 0.46 × 1 = 0.08.
Labels: Record position / Weight
Remember: Hamming still tapers both ends but leaves a small weight when the cosine is one.
Screen: Hamming curve on the same 0–1 weight range as Hann; show beginning and middle markers. Moves: Two leading dots traverse the Hann reference and Hamming curve together in about two screen seconds, separating most at the ends.
Steps: Trace the first portion of the faint Hann curve, then move the Hamming start point up from the original zero position. > Move the start cosine into the expression, put 0.08 on the dot and draw the Hamming curve through its middle. [Text 1] [Text 2] [Remember]
Data: synthetic: periodic Hamming, coefficients in spectrum_values.py; edge in draft_values.py
Why here: The comparison gives the small coefficient changes a visible meaning.
Talk: Both weight curves peak at one in the middle. | Our comparisons use the periodic version stated in the calculation. | A higher edge weight here does not predict every nearby line height.

## 112. `why-harris-tones` topic 5, why, 1.3 min (ends at 150.4)
**Why change windows? Harris showed a strong tone hiding a weak one.**
Text: Harris placed a 0.01-amplitude tone at bin 16 beside a unit tone at bin 10.5. The rectangular case hid the weak tone. / Changing the window can help uncover a weak neighbour.
Labels: Calculated example / Bins 10.5 and 16 / Schematic
Screen: A strong and a weak schematic wave on two tracks, their sum, and a ruler with bins 10.5 and 16. No new peak heights. Moves: both waves run from left to right in 3 s and add at one moving cursor; the weak wave is only just visible.
Steps: The strong and the weak wave run and add; the sum looks like the strong wave alone. > The rectangular cut lets the strong wave's leakage flow over bin 16 and cover the weak tone. [Text 1] > A softer window squeezes the ends of the running sum, the leakage sinks and the weak tone rises into view. [Text 2]
Data: E41
Why here: The source establishes a concrete problem before students try the separate course simulation.
Talk: The source example is calculated, not recorded. | The weak input in Harris is 0.01. | Our next simulations will use a different weak input of 0.02.

## 113. `taper-leakage` topic 5, before_after, 1.8 min (ends at 152.2)
**Hann reduces distant leakage and widens the central peak.**
Text: At 10 and 11 Hz: 0.85 each with Hann. At 9 and 12 Hz: 0.17 each. Next: about 0.02.
Labels: Time (s) / Weight / Frequency (Hz) / Amplitude (units) / Slowed playback
Remember: Tapering changes where leakage is strongest, reducing far-away levels while broadening the peak.
Screen: E 10.5 Hz, 0–1 s inset and 6–16 Hz, 0–1 unit plot. Untapered faint outline and tapered solid blue. Moves: The trace tip advances through the same captured second in three screen seconds, dragging both unweighted and selected weighted trace tips together.
Steps: Trace the untapered record from left to right with its tip aligned to the passing time cursor and grow the rectangular spectrum when it reaches the edge. > Switch to Hann, multiply the time samples visibly at the ends and update the plot using amplitude normalisation by weight sum. > Sweep the frequency cursor from the central pair outward, stopping at each follower pair as its value tag moves to the tip. [Text 1] [Remember]
Slider: Rectangular/Hann switch starts Rectangular; update both plots on the same step.
Data: synthetic: E, coherent-gain-corrected amplitude
Why here: The paired views connect a visible edge fade to a different distribution of matches.
Talk: Notice the edges get less weight. | At the middle of the spectrum the affected peak region is wider. | Distant bins drop by more than the nearest neighbours.

## 114. `weak-sixteen` topic 5, signal, 2 min (ends at 154.2)
**Lower leakage can make a weak 16 Hz tone visible.**
Text: Weak tone alone: −34 dB. Strong-tone leakage at 16 Hz: −26 rectangular, −54 Hann, −45 Hamming.
Labels: Frequency (Hz) / Amplitude (dB re 1) / Strong only / Both tones
Remember: Compare the weak component with the strong component's leakage at that frequency.
Screen: F, 13–19 Hz and −70 to −15 dB; use dashed blue strong-only, black both, orange weak reference at 16 Hz. Moves: A comparison cursor sweeps right through the displayed frequency interval in two screen seconds, and the strong-only and combined lines redraw at each taper change.
Steps: Show the rectangular comparison, where the dashed trace passes above the orange reference and both traces nearly overlap. > Switch to Hann then Hamming and redraw the passing traces under the cursor, while the fixed orange reference exposes the visible peak in black. [Text 1] [Remember]
Slider: Rectangular/Hann/Hamming selector, starts Rectangular. Strong-only dashed trace always visible.
Data: synthetic: F, 10.5 Hz at 1 plus 16 Hz at 0.02; dB re unit amplitude
Why here: The fixed weak target and moving leakage show when it becomes interpretable.
Talk: Our weak input is 0.02, twice the amplitude used by Harris. | This is not two powers stacked in dB: the transform contributions add before taking magnitude. | At the same measurement frequency both soft tapers expose the weak tone here.

## 115. `why-window-trade` topic 5, why, 1.2 min (ends at 155.4)
**Why compare windows? A technical report describes a trade-off.**
Text: A gravitational-wave laboratory report gives a Hann peak width of 1.44 bins at −3 dB. / A window can improve leakage while making the central peak wider.
Labels: Schematic / Hann peak / −3 dB width
Screen: One schematic response curve with −3 dB crossing bracket; no additional widths or lobe values. Moves: The schematic Hann curve draws from left to right in two screen seconds, then the width gauge descends to the reported −3 dB level and spreads horizontally.
Steps: Draw the report's Hann response schematic with the peak centred on the test frequency. > Lower a guide to minus three decibels and span the two intersections with the reported width. [Text 1] > Keep the central response trace visible and move the bracket between its two half-power crossings to emphasise the measured width. [Text 2]
Data: E42
Why here: Naming the measurement level sets up why other width conventions give other numbers.
Talk: The report discusses height accuracy and leakage too. | This value uses half-power crossings. | The next slides will compare a different width, out to the first minimum.

## 116. `lamp-spill` topic 5, analogy, 1.3 min (ends at 156.7)
**A light pattern can have a bright centre and faint outer patches.**
Labels: Centre patch / Outer patches
Remember: The main lobe and side lobes describe different parts of one peak's spread.
Screen: Schematic lamp with central patch and dimmer separate outer patches on floor strip. Moves: The lamp's middle patch expands outward over one screen second; the separated outer patches fade as a second illustrated lamp setting takes effect.
Steps: Switch on the lamp and draw outward from the centre until the growing patch reaches the first dark stripe. > Fade the outer patches independently and expand the centre patch in a second schematic light setting. [Remember]
Data: illustration
Why here: Centre patch models the main response; outer patches model separated side responses.
Talk: We judge the centre width and outer height separately. | The floor painting is a visual analogy, not a calculation for a lamp. | The actual plot shows a frequency response with minima between lobes.

## 117. `central-lobe` topic 5, definition, 1.4 min (ends at 158.1)
**The main lobe is the central peak around the tested tone.**
Text: Centre to first zero: 1 bin for rectangular, 2 bins for Hann and Hamming.
Labels: Offset (bins) / Relative amplitude / First zero
Remember: A wider main lobe can make two nearby tones harder to distinguish.
Screen: G, central response curves −3 to 3 bins with unit peak, blue solid and alternative dashed styles. Moves: Three offset cursors move from each curve's centre toward its first zero in two screen seconds, extending the distance brackets behind them.
Steps: Grow each central curve from its centre out toward the first zero and move a cursor ahead of the growing right-hand edge. > Slide each centre-to-minimum bracket down to the offset ruler and keep the three compared distances aligned at zero. [Text 1] [Remember]
Data: synthetic: G; periodic windows and first-null half-widths
Why here: The bracket direction fixes the definition and separates the width measurement from side height.
Talk: Here half-width is defined by the first zero. | The report's 1.44 bins was a different, full −3 dB width. | A broader central response may merge nearby components.

## 118. `outer-lobes` topic 5, definition, 1.5 min (ends at 159.6)
**A side lobe is a smaller response peak beyond the main lobe.**
Text: Highest: rectangular −13 dB; Hann −31 dB; Hamming −43 dB.
Labels: Offset (bins) / Relative level (dB) / Highest side lobe
Remember: Lower side lobes reduce how strongly a large tone can show up away from its centre.
Screen: G, small multiples of 0–12 bins offset, common 0 to −65 dB vertical range. Moves: Guides descend from the common central level over two screen seconds in each panel, then slide horizontally to the highest peak beyond the first minimum.
Steps: Sweep each cursor right from the zero-decibel main peak and extend the shaded outer comparison region when it passes the first minimum. > Sweep a level guide down to each highest remaining peak and attach its rounded level. [Text 1] [Remember]
Data: synthetic: G highest side lobe relative to unit peak
Why here: Common decibel axes make it possible to compare a different criterion from width.
Talk: These are responses of the weights alone. | Levels of particular leakage bins depend on offset. | The highest side lobe gives one summary of distant masking risk.

## 119. `close-versus-weak` topic 5, limits, 1.8 min (ends at 161.4)
**A taper can expose a weak tone and blur close tones.**
Text: At 1 s with Hann, true tones at 10 and 11 Hz give peaks near 9.5 and 11.5 Hz in this display.
Labels: Frequency (Hz) / Amplitude (units) / True tones / Read peaks / Slowed playback
Remember: Choose a taper for the measurement goal and check that close frequency estimates stay credible.
Screen: H Hann 1 s dense guide, 8–13 Hz and 0–1.5 units; solid line and dashed true-rate markers. Moves: A blue cursor makes a three-screen-second playback pass through the known tones before a separate cursor draws the spectral guide left to right.
Steps: Run the two known tone tips right across their inset and drop markers from their rate labels to 10 and 11 Hz before tracing the estimate. > Draw the Hann curve and drop its two nearby maxima to the ruler, leaving both true-rate guides visible. [Text 1] [Remember]
Data: synthetic: H, dense visualisation, observed maxima rounded to 0.5 Hz
Why here: A student can see how a clean-looking peak can still be misplaced.
Talk: This is the specific two-tone, equal-size simulation. | The Hann response gave lower distant leakage in the earlier weak-tone case. | If close rates matter, record longer and compare window choices.

## 120. `outline-use-lines` topic 6, outline, 0.8 min (ends at 162.2)
**Use lines to make a decision**
Screen: Blue panel with the application card current and an icon of a motor.
Steps: Reveal the active card with its decision arrow; future timing card stays pale.
Data: illustration
Why here: Shift from interpreting plots to acting on them.
Talk: Decide which physical quantity you want. | Read the parts of the spectrum that address it. | Then check what else could produce the same reading.

## 121. `why-gearbox` topic 6, why, 1.4 min (ends at 163.6)
**Why monitor vibration spectra? A gearbox's overall level missed a clue.**
Text: Before a bearing failure, overall RMS showed no change. The envelope spectrum showed bearing peaks months earlier with a well-chosen band. / A selected-band envelope can expose bearing repeats hidden by an overall level.
Labels: Schematic / Overall RMS / Selected-band envelope
Screen: Schematic rolling-element bearing with marked inner ring above two study-analysis lanes. No damage geometry, pulse height or bearing rate is shown. Moves: the inner ring turns clockwise once in three screen seconds as the rolling elements travel around it and the study's timeline cursor advances to the right.
Steps: Rotate the shaft as the chronology cursor traverses the observed interval and place the unchanged RMS result along that path. > Continue turning the shaft and move the cursor to the earlier reported envelope-peak timing under the selected-band condition. [Text 1] > Keep the schematic shaft rotating while two guides advance through the overall and selected-band paths, retaining their different reported findings. [Text 2]
Data: E43
Why here: This case gives a condition in which an overall vibration number concealed useful differences.
Talk: The envelope is the outline of vibration after band selection. | A fixed band in the study did not show a clear difference. | The classifier also made errors.

## 122. `equal-level-motor` topic 6, apply, 1.8 min (ends at 165.4)
**Two motor records can share a power while their spectra differ.**
Text: Baseline: only 25 Hz, total power 0.645 units². Comparison: 25, 50 and 75 Hz, same total.
Labels: Frequency (Hz) / Amplitude (units) / Baseline / Comparison / Slowed playback
Remember: Equal overall power can hide a changed pattern of vibration components.
Screen: Two motor spectra, 0–80 Hz and 0–1.2 units. Baseline is a 25 Hz cosine with peak size √(2 × 0.645). Comparison is M: blue 25 Hz, orange 50 Hz, purple 75 Hz. The same power badge stands above each panel. Moves: Two rotating shaft marks make one clockwise turn per screen second; two inset tips draw one shaft cycle per turn, then stems grow together.
Steps: Draw the first spectrum with only its blue line and attach the 0.645 power card. > Draw the M spectrum with its three lines, then highlight the orange and purple additions under unchanged power cards. [Text 1] [Remember]
Data: synthetic: M compared with equal-power 25 Hz cosine; draft_values.py
Why here: Holding the aggregate fixed shows precisely what is gained from inspecting line composition.
Talk: The single-tone baseline amplitude was chosen to match mean-square power. | The comparison has 0.5 and 0.2 unit lines at the higher multiples. | Flag a repeatable change against baseline and inspect operating conditions before naming a fault.

## 123. `why-whale-call` topic 6, why, 1.3 min (ends at 166.7)
**Why identify acoustic events by frequency? Buoys listened for whales.**
Text: In 2022, buoys searched changing frequencies for right-whale upcalls around 80–250 Hz and about 1 s long. / A characteristic frequency glide gives the buoy a pattern to look for.
Labels: Schematic / Buoy / Upcall profile
Screen: Buoy and schematic sea on the left, then a documented approximate upcall band on the right with time and frequency orientation. Moves: the buoy bobs up and down while call rings spread right toward the hydrophone, and the call-profile tip runs up and right in about two screen seconds.
Steps: Bob the buoy gently and move a signal token up its schematic hydrophone line into the monitor card. > Run the display point right and upward along the supported call band, keeping the point labelled schematic. [Text 1] > Send a schematic call ring towards the hydrophone and let the rising tip trace the documented upcall shape once more. [Text 2]
Data: E44
Why here: The call description has a frequency range as well as a change over time.
Talk: This was an offshore wind construction-area demonstration. | On one day whales were detected and located repeatedly over two hours. | This slide gives no detection rate or claim about ship strikes.

## 124. `sound-event-match` topic 6, apply, 1.5 min (ends at 168.2)
**An event's frequency band can help select it for review.**
Text: This example contains 5 and 20 Hz components. A match at 20 Hz flags the higher-rate event for a timing check.
Labels: Frequency (Hz) / Amplitude (units) / Review band
Remember: Use characteristic frequency content to flag a candidate event, then verify its timing and shape.
Screen: L full record spectrum over 0–25 Hz and 0–1 unit. Blue at 5 and orange at 20; include the actual neighbouring values. Moves: The full-record spectral cursor moves left to right in two screen seconds, then the selected band bracket slides toward the orange candidate.
Steps: Draw both stems and the surrounding spectral values, then lower a narrow reference band around 20 Hz. > Move the cursor to the orange candidate and slide its 20 Hz tag toward the timing-review tray, leaving the plot unaltered. [Text 1] [Remember]
Data: synthetic: L; equal-amplitude segments, full record magnitude
Why here: The procedure answers whether a candidate frequency is present and leaves timing as a separate question.
Talk: The simulated event templates are grouped by rate. | A full-record line cannot show when the likely event happened. | A real identification also needs a pattern, threshold and context.

## 125. `why-valve-speed` topic 6, why, 1.3 min (ends at 169.5)
**Why read motor speed? A valve patent uses a current spectrum.**
Text: The patent example reports a speed peak at 29.3 Hz and a slip-frequency peak at 2.8 Hz from motor current. / A motion-related peak in current gives an indirect reading of shaft speed.
Labels: Patent example / Motor current / Peak locations / Schematic
Screen: Valve and motor-current icons feeding two labelled frequency markers without line heights. Moves: A schematic rotor mark rotates clockwise continuously once per screen second; a current-record icon then moves from it toward the analysis ruler.
Steps: Spin the schematic shaft and move a current-record icon from its sensor to the patent-example result ruler. > Slide the two reported result tags along the ruler, stopping at 29.3 and 2.8 Hz and leaving their distinct roles attached. [Text 1] > Keep the schematic shaft turning as the cursor crosses the 29.3 Hz speed location and then stop it on the separate slip tag. [Text 2]
Data: E45
Why here: The example shows where speed can be visible when a valve sensor is unavailable.
Talk: This is the inventors' own example in a patent. | The motor has four poles and a 60 Hz electrical supply. | The two peak labels answer different questions.

## 126. `read-shaft-rpm` topic 6, apply, 1.6 min (ends at 171.1)
**Use the shaft line to estimate motor rpm.**
Text: 25 turns/s × 60 s/min = 1,500 rpm. The 50 and 75 Hz lines are multiples.
Labels: Frequency (Hz) / Amplitude (units) / Shaft candidate / Slowed playback
Remember: Identify the shaft component using operating information before converting its frequency to rpm.
Screen: M spectrum, 0–80 Hz and 0–1 unit; an independently confirmed shaft-rate band encloses 25 Hz, and spacing brackets mark multiples. Moves: One clockwise shaft mark turn takes one screen second and moves the corresponding blue waveform tip through one cycle in an inset.
Steps: Spin the shaft-reference mark and grow the three candidate stems in order while the reference band slides over the blue one. > Move 25 to the conversion tray, add the seconds-per-minute factor and return 1,500 rpm to the motor. [Text 1] [Remember]
Data: synthetic: M, known shaft reference
Why here: A verified reference and equal multiples justify selecting the correct line instead of taking an arbitrary peak.
Talk: Check a plausible speed range or a tachometer reference when available. | The higher peaks may still be larger in other machines. | Frequency times sixty converts turns per second to turns per minute.

## 127. `why-robot-arm` topic 6, why, 1.3 min (ends at 172.4)
**Why detect resonance? A modelled robot arm rang after moving.**
Text: In a computer model of an unloaded shuttle arm, shaped commands reduced residual vibration by a factor of 25. / A natural rate gives engineers a target when shaping a move.
Labels: Schematic / Model study / Residual vibration
Screen: Schematic unloaded shuttle arm in two versions, plain and shaped command, marked as a computer model. No vibration rate is given. Moves: both arms swing through the same arc in 2 s and then stop; the tip of the plain one keeps swaying.
Steps: Both arms swing clockwise through the same arc and stop at the same place. > The tip of the plain arm sways on while the shaped arm is almost still; the reported factor of 25 stands between them. [Text 1] > Repeat the move and let both tips draw their running traces: one rings down, one is nearly flat. [Text 2]
Data: E46
Why here: The comparison makes a post-move measurement matter to command design.
Talk: The result is from a computer model. | The checked passage gives no natural-frequency values. | We next use a separate simple oscillation to show how to locate a candidate peak.

## 128. `push-in-step` topic 6, analogy, 1.3 min (ends at 173.7)
**A push at the right moment makes a swing build up.**
Labels: Swing / In-step pushes / Out-of-step pushes
Remember: A forcing rate near a natural mode can make a response build through resonance.
Screen: Silent small swing inset beside two impulse cue rails; keep initial excursions equal. Moves: The seats swing back and forth over two seconds per modal cycle at a display pace, with impulse marks meeting the blue arc at the same phase each time.
Steps: Set both illustrated swings at the same starting position and cue a push as the blue swing passes its marked point. > Align later blue pushes with the same phase; cue mismatched orange pushes and compare the resulting excursions. [Remember]
Data: illustration
Why here: Swing models a natural mode, pushes model a driving input, and excursion models response.
Talk: The timing of the pushes matters. | The swing is a single simple mode here. | A robot can have several modes and their response depends on load and damping.

## 129. `define-resonance` topic 6, definition, 1.5 min (ends at 175.2)
**Resonance is a strong response when forcing is near a natural frequency.**
Text: Illustration: forcing at 25 Hz matches a 25 Hz mode. Their frequency ratio is 1.
Labels: Forcing rate / Natural rate / Response / Schematic
Remember: Compare forcing frequency with the independently estimated natural mode.
Screen: Schematic response peak over forcing rate, two 25 Hz tags meet at its central marker; no invented gain. Moves: The forcing tag sweeps right across the ruler over two screen seconds; a schematic response marker climbs the curve until the tag meets the fixed natural rate.
Steps: Set the forcing marker moving toward the stationary natural-frequency tag and start tracing the response before the two coordinates meet. > Move the forcing tag onto the mode, divide the two equal rates and highlight the high-response region. [Text 1] [Remember]
Data: synthetic: matched rate derived from M as an illustrative mode, draft_values.py; schematic response
Why here: Two rate tags make clear what needs to be compared before calling a response resonant.
Talk: The one-mode example is illustrative. | Damping and sensor position affect the measured size and peak shape. | A coincident line alone does not prove a causal mechanism.

## 130. `robot-review-peak` topic 6, apply, 1.7 min (ends at 176.9)
**A post-move vibration spectrum locates a mode to check.**
Text: The simulated ring-down has its largest line near 25 Hz. Compare that rate with the command's forcing.
Labels: Time (s) / Reading (units) / Frequency (Hz) / Amplitude (units) / Slowed playback
Remember: Look for repeatable post-move peaks and check them against how the robot was driven.
Screen: Simulated 25 Hz cosine decaying as exp(−2t), 1,000 samples/s for 2 s. Time plot: 0–2 s and ±1 unit. Frequency plot: 0–80 Hz, 0–0.3 peak units. Moves: A front dot travels along the damped trace left to right over four screen seconds and its shrinking excursions align with the modelled oscillator to the left.
Steps: Mark command end at the first sample and draw the decaying motion after it on the time axes. > Draw the spectrum across the frequency ruler and move the peak location near 25 Hz from its foot into the command-review panel. [Text 1] [Remember]
Data: synthetic: M-based damped cosine, parameters and checks in draft_values.py
Why here: The spectrum identifies a place to investigate while the trace confirms it is post-move motion.
Talk: Find a peak and then compare it with the command content. | Change in input and reproducible response provide stronger evidence. | The original case used command shaping in a simulation.

## 131. `why-whisper-input` topic 6, why, 1.2 min (ends at 178.1)
**Why extract frequency features for AI? Whisper uses an audio picture.**
Text: Whisper was trained on 680,000 hours of audio and takes an 80-channel mel spectrogram from 25 ms windows. / Frequency features are part of the model's specified audio input.
Labels: Audio / Model input / Whisper / Schematic
Screen: Audio input, unnumbered feature grid, then model box. The grid is schematic and does not replay training audio. Moves: an unscaled waveform tip moves right toward the input stage over three screen seconds, where successive feature tiles roll toward the model.
Steps: Run the schematic audio tip toward the input representation and slide the first feature tile out along the model path. > Advance feature tiles toward the model while attaching the reported channel count and frame duration to their input lane. [Text 1] > Sweep across the schematic tiles left to right while they enter the model in time order. [Text 2]
Data: E47
Why here: The published model makes preprocessing a concrete part of the AI system.
Talk: Whisper reads the transformed representation shown. | The paper does not attribute model quality to that representation alone. | For our example, choose features that answer a known operating question.

## 132. `feature-two-heights` topic 6, innovate, 1.7 min (ends at 179.8)
**Two line heights can form a small feature vector.**
Text: For A with both tones: [2, 1]. With only blue: [2, 0].
Labels: 3 Hz height / 8 Hz height / Feature vector / Slowed playback
Remember: Choose feature bins to match the task and keep their ordering fixed across records.
Screen: A stems on 0–10 Hz and 0–2 units, with two ordered feature slots below. Moves: The waveform leading tip travels left to right over three screen seconds per recorded second; the two feature tags drop vertically when the matching stems finish growing.
Steps: Trace both wave components to the record's end, grow their stems and slide the two height tags into the fixed feature slots. > Switch off the orange component while tracing the new blue-only wave, dropping only the second feature slot to zero. [Text 1] [Remember]
Data: synthetic: A switch states
Why here: This demonstrates feature extraction and an interpretable comparison before any model training.
Talk: Both feature columns need stable definitions. | If acquisition changes, recheck what the fixed bins mean. | A model can learn from these features only if they track something relevant to its task.

## 133. `why-drive-current` topic 6, why, 1.3 min (ends at 181.1)
**Why analyse power quality? A factory drive drew distorted current.**
Text: One 112 kW drive showed 129.88% current distortion on one phase. The third harmonic was 80% of the fundamental. / Measuring multiples shows how much of the distortion comes from one harmonic.
Labels: Machine current / One phase / Third harmonic / Schematic
Screen: Schematic factory motor with its drive, one phase wire and a running current wave. The wave shape is illustrative. Moves: the motor shaft turns clockwise once in 2 s and the bent current wave runs from left to right along the wire.
Steps: The shaft turns and the bent current wave runs along the wire. > The wave separates into a base wave and a wave three times as fast; the reported percentages rise beside them. [Text 1] > Both waves run on and add up again to the bent shape, so that students see where the distortion comes from. [Text 2]
Data: E48
Why here: A machine-level result gives distortion and one harmonic distinct meanings.
Talk: The values concern current at one machine. | IEEE 519 limits cited by the report concern the grid connection. | The source describes a risk, so the slide makes no compliance decision.

## 134. `current-third` topic 6, apply, 1.6 min (ends at 182.7)
**A current spectrum shows whether a third harmonic is present.**
Text: Bench example: 60 Hz line at 1 A peak; 180 Hz line at 0.5 A peak. Third harmonic: 50% of the fundamental.
Labels: Frequency (Hz) / Peak current (A) / Base / Third / Slowed playback
Remember: Use the known supply frequency to locate multiples and compare their current on the same scale.
Screen: One-second bench record at 1,000 samples/s: blue base cosine and purple third harmonic. Spectrum shows 0–200 Hz and 0–1 A peak. Moves: The simulated current trace sweeps right from time zero, with one second covered in three screen seconds; matched output stems then grow on the fixed axis.
Steps: Run the simulated current tip through its record and step three base-rate spans rightward from zero toward the third-rate marker. > Grow both stems and slide their heights into numerator and denominator, then return 50% to the purple third-harmonic readout. [Text 1] [Remember]
Data: synthetic: bench current, parameters and computation in draft_values.py
Why here: A selected line answers a narrower question than total distortion, which includes all harmonics.
Talk: Read peak currents on the same basis. | The lab example was chosen independently from the report. | An engineering decision also needs the measurement point and operating condition.

## 135. `compare-operating-condition` topic 6, limits, 1.3 min (ends at 184)
**A changed spectrum can have more than one explanation.**
Text: Check speed, load and sensor position before calling a change a fault.
Labels: Reference / New record / Operating notes / Schematic
Remember: Treat a changed line as a clue, then compare records taken under comparable conditions.
Screen: Two schematic machines with sensors, traces and unnumbered spectra: reference and new record. No diagnosis. Moves: both shafts turn clockwise and their traces run from right to left; the second shaft turns a little faster and pulls a heavier load.
Steps: Both shafts turn, both traces run and the two spectra grow; the second one looks different. > The faster shaft slows to the reference speed and the lines slide back to the same places; then load and sensor position are matched too. [Text 1] [Remember]
Data: illustration
Why here: A deliberate unresolved conclusion mirrors the opening warning about a frequency match.
Talk: A changed load can change normal vibration. | Speed changes move the expected line locations. | Use a further measurement or an independent check before deciding the cause.

## 136. `decision-target` topic 6, goal, 1.2 min (ends at 185.2)
**Start with the decision the measurement must support.**
Text: A speed estimate needs a shaft line. A vibration comparison needs a reference under matching conditions.
Labels: Speed question / Condition question / Schematic
Remember: Choose the frequency readout that corresponds to the physical question.
Screen: One schematic turning motor with its running trace feeds two questions: how fast, and has anything changed? Moves: the shaft turns clockwise once in 2 s and the trace runs from right to left all the time.
Steps: The shaft turns and the trace runs; for the speed question one line rises and a pointer drops to its foot. > For the condition question a second trace runs in, taken under matching conditions, and both spectra slide over each other to show the difference. [Text 1] [Remember]
Data: illustration
Why here: The two plots give students distinct end products for similar-looking data.
Talk: The fastest useful readout depends on the decision. | The whole spectrum is available, but every number need not be reported. | Next we ask what data to keep if the change happened at a particular time.

## 137. `outline-when` topic 7, outline, 0.8 min (ends at 186)
**Keep track of when**
Screen: House panel final card shows timeline to frequency plot, all cards at full opacity.
Steps: Reveal the final card's timing drawing while holding the previous application card visible.
Data: illustration
Why here: Use a direct counterexample to make the need for time information unavoidable.
Talk: One of the earlier examples has two events. | Now we reverse their order and compare the plots. | We finish with a picture that could keep both facts.

## 138. `why-detector-time` topic 7, why, 1.4 min (ends at 187.4)
**Why locate an event in time? A detector glitch preceded a merger.**
Text: Livingston recorded a short instrumental burst 1.1 s before the 2017 neutron-star merger. / Locating the burst in time keeps it separate from the event the team was studying.
Labels: Schematic / Instrument burst / Merger
Screen: Schematic pair of stars, a running detector trace and a time ruler with −1.1 s and 0. The trace is illustrative. Moves: the two stars circle each other faster and faster while the trace runs from left to right in 3 s.
Steps: The stars circle and the trace starts to run. > A short burst shoots through the trace at −1.1 s; the stars merge at 0 and a bracket opens between the two moments. [Text 1] > Run it again in slow motion so that students see the burst pass first and the merger follow. [Text 2]
Data: E49
Why here: The time offset matters to deciding how to treat a short instrumental event.
Talk: The saturation was shorter than five milliseconds. | The team used time-series and time-frequency pictures. | We link that treatment to information missing from a single full-record magnitude view.

## 139. `reverse-delivery` topic 7, analogy, 1.2 min (ends at 188.6)
**A final inventory can hide the order of deliveries.**
Labels: First delivery / Second delivery / Inventory
Remember: A summary of which components occur can lose when they occurred.
Screen: Two delivery rows: blue then orange above, orange then blue below; identical count tally at right. Moves: Crates enter their time slots from the left one per screen second, then move to the identical count trays despite their different delivery sequence.
Steps: Slide a blue crate into the first row's earlier slot and an orange crate into the later slot one screen second after it. > Reverse those moves in the lower row, then draw both rows into identical colour-count inventories. [Remember]
Data: illustration
Why here: Delivery order represents time order, colours represent event types, and the final counts represent a magnitude summary.
Talk: Both deliveries can be identified in the final count. | Nothing in the count alone tells which arrived first. | A spectrum is a correspondence of magnitudes, not literally a crate count.

## 140. `reversed-order-spectra` topic 7, goal, 1.8 min (ends at 190.4)
**Reversing the record leaves the magnitude spectrum unchanged.**
Text: 5 Hz then 20 Hz, or the reverse: both line heights are 0.5 units.
Labels: Time (s) / Frequency (Hz) / Amplitude (units) / Slowed playback
Remember: A whole-record magnitude spectrum cannot tell whether the 5 Hz event came first.
Screen: L, 0–2 s and −1 to 1 time plots, 0–25 Hz and 0–1 unit spectrum. Blue and orange segments; all computed stems shown. Moves: Leading points traverse the two seconds in four screen seconds per pass; direction of input sample order switches, but the output stems rise back to the same heights.
Steps: Draw the slow blue segment and fast orange segment under one moving point, then grow the two original stems from their bases. > Reverse the samples into the lower time plot and overlay its magnitude stems on the unchanged spectrum. [Text 1] [Remember]
Slider: Reverse record selector, starts original. Both traces stay available under the same scale.
Data: synthetic: L, 200 samples/s; exact time reversal
Why here: An exact magnitude match makes the loss of time ordering testable.
Talk: We reverse the complete list of samples, including their local alignment. | The magnitudes of every line agree to numerical precision. | Phase can change. The statement here is about magnitude.

## 141. `why-wind-speed-change` topic 7, why, 1.2 min (ends at 191.6)
**Why check for changes? A speeding turbine can smear FFT peaks.**
Text: A wind-energy study says changing shaft speed spreads gearbox features over several bins. It resampled by shaft position. / When speed changes within a record, gearbox features no longer stay at single rates.
Labels: Schematic / Changing shaft speed / Smeared peak
Screen: Schematic turbine-to-gearbox view and an unnumbered output ruler. Moves: the marked shaft speeds up clockwise over three screen seconds, while a schematic trace sweeps right with progressively shorter cycles and the unnumbered output peak spreads across neighbouring marks.
Steps: Move the shaft-position markers progressively closer as a schematic indication of changing speed during one record. > Sweep the schematic output cursor across several affected bins as their peaks rise, and slide the paper's resampling note alongside. [Text 1] > Follow the schematic shaft markers as their intervals shrink and let the output bins spread without assigning a rate. [Text 2]
Data: E50
Why here: The study shows a failure of interpreting one spectrum as a fixed operating condition.
Talk: The paper's passage provides no error rate. | The shaft position gives the study a useful reference. | We will focus on why the whole-record summary spreads the rates.

## 142. `rising-rate` topic 7, limits, 1.6 min (ends at 193.2)
**A changing rate can make one component spread across frequencies.**
Text: The simulated signal speeds up from 5 to 20 Hz. The whole-record spectrum spreads over a band.
Labels: Time (s) / Reading (units) / Frequency (Hz) / Amplitude (units) / Slowed playback
Remember: A broad band in a whole-record spectrum can come from a single component whose frequency changes.
Screen: A 5–20 Hz continuous-phase linear sweep, 200 samples/s for 2 s. Time plot 0–2 s, ±1 unit; amplitude spectrum 0–25 Hz, 0–0.4 units. Moves: Move the trace front right over four screen seconds for the two-second record; its cycle transitions accelerate while the time cursor moves uniformly.
Steps: Move a time cursor along the trace and draw shorter wave cycles towards the right, leaving earlier cycles visible. > Draw the full-record amplitude spectrum and mark the swept interval above its spread of lines. [Text 1] [Remember]
Data: synthetic: L-related linear sweep, draft_values.py
Why here: One visibly changing oscillator prevents interpreting the broad plot as simultaneous steady tones.
Talk: The instantaneous rate rises over the record. | The full-record plot summarises the contribution across rates. | It cannot show the direction of the change from the magnitude alone.

## 143. `why-redoubt` topic 7, why, 1.3 min (ends at 194.5)
**Why keep time and frequency together? A volcano's tremor sped up.**
Text: Redoubt's tremor went from below 1 Hz to 30 Hz in under 10 minutes before six nearly consecutive explosions. / Keeping the time axis shows the direction of the changing tremor rate.
Labels: Schematic / Below 1 Hz / 30 Hz
Screen: Schematic volcano with a ground sensor, a running tremor trace and a time-frequency view with the marks below 1 Hz and 30 Hz. The path between them is schematic. Moves: the ground trembles, slowly at first and then faster; the trace runs from left to right and a point climbs in the view above it.
Steps: The ground trembles slowly and the trace shows wide waves. > The tremor speeds up, the waves crowd together and the point climbs towards 30 Hz; then the trace becomes quiet. [Text 1] > Play the climb again with a time pointer that moves right while the pitch point rises. [Text 2]
Data: E51
Why here: The path and event annotation are clear only when time survives the analysis.
Talk: The examples include 10 to 60 seconds of relative quiet afterward. | These pictures were analysed retrospectively. | The report does not establish a warning system.

## 144. `pegboard-calendar` topic 7, analogy, 1.3 min (ends at 195.8)
**A board can keep a label's type and its time together.**
Labels: Earlier / Later / Blue type / Orange type
Remember: Time-frequency analysis keeps both the rate of a component and when it appeared.
Screen: Two-by-two board with time columns and category rows, sliding blue and orange tiles. Moves: Tiles slide one column per screen second, taking a short detour around each other when switching the earlier and later times.
Steps: Slide the blue tile into the earlier column and orange tile into the later one while keeping their row labels fixed. > Move the two tiles past each other into opposite time columns and keep them at their original row levels. [Remember]
Data: illustration
Why here: Columns model time, rows model frequency and tiles mark component presence.
Talk: A tile position preserves two facts at once. | Real displays also show strength with brightness or shading. | The board explains how to read the picture rather than how it is made.

## 145. `time-frequency-idea` topic 7, definition, 1.4 min (ends at 197.2)
**Time-frequency analysis describes rates together with when they occur.**
Text: In this example, 5 Hz belongs to the first second and 20 Hz to the second.
Labels: Time (s) / Frequency (Hz) / Component present / Schematic
Remember: A joint description answers which frequencies are present and when they occur.
Screen: Clean two-axis presence drawing of L on 0–2 s, 0–25 Hz, with medium blue at 5 and orange at 20. Moves: A tip sweeps from 0 to 2 seconds in four screen seconds, extending the blue horizontal mark and then the orange mark at their separate known heights.
Steps: Move the time tip along the lower ruler and raise a guide at the current time toward the marked rates. > Advance the blue mark through the first second and the orange mark through the second while the moving guide stays aligned vertically. [Text 1] [Remember]
Data: synthetic: L, schematic map from known segment labels
Why here: Simultaneous axes fix the ambiguity of the earlier magnitude overlay.
Talk: We already know the two segments from the simulation. | The drawing shows what a joint description should retain. | Part 11 will explain methods for obtaining that picture from a measurement.

## 146. `spectrogram-picture` topic 7, definition, 1.4 min (ends at 198.6)
**A spectrogram uses shading to show frequency strength over time.**
Text: Time runs left to right. Higher rows mean higher frequencies. Darker marks mean stronger content.
Labels: Time (s) / Frequency (Hz) / Strength / Schematic
Remember: Read time, frequency and the shading key together to interpret the picture.
Screen: Schematic L spectrogram-like panel 0–2 s and 0–25 Hz with labelled tonal tracks and grayscale key; blue and orange edge markers. Moves: The sweep front travels left to right over four screen seconds, depositing strength shading behind it at the current known frequency.
Steps: Sweep the cursor towards one second, rolling shading behind it across the 5 Hz row while the orange row remains empty. > Move the cursor into the second interval, leaving the blue track in place and depositing orange-track shading behind the advancing front. [Text 1] [Remember]
Data: synthetic: L; schematic display of known components, no computed spectrogram
Why here: Students practise reading all three quantities without opening a new processing method.
Talk: The axes tell us when and which rate. | The shade key gives strength and must be read for each display convention. | Our idealised tracks omit edge transitions. Later examples will show what measured pictures look like.

## 147. `filter-bridge` topic 0, close, 1.1 min (ends at 199.7)
**A frequency picture helps us decide what to keep.**
Text: A filter is the next step when a component should be kept or reduced.
Labels: Wanted band / Other components
Screen: Running mixture of a slow and a fast wave beside its spectrum, with a band bracket. No filtered result is shown. Moves: the mixture runs from right to left all the time and its lines stand and pulse gently in the spectrum.
Steps: The mixture runs and its lines rise in the spectrum. > The band bracket slides along the ruler and stops around the wanted line, while the full mixture keeps running unchanged. [Text 1]
Data: illustration
Why here: The last picture turns the analysis into the decision that opens Part 7.
Talk: We have learned to find components and question what they mean. | Sometimes one band contains the information our task needs. | Part 7 asks how to keep it while reducing components elsewhere.
