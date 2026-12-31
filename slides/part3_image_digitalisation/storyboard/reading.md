# Digitalisation of Images and Multidimensional Signals

Topic 1: Signal dimensions. Take-home: One address describes time. Two describe a place in a picture. Depth, time or wavelength can add another address.
Topic 2: Camera to grid. Take-home: A sensor collects light at many positions. Readout sends the readings onward. The converter chooses the stored levels.
Topic 3: Ways to store colour. Take-home: One picture can be stored as a decision, a shade or several colour readings at each position.
Topic 4: Image quality. Take-home: Match detail to the task. Keep meaningful shade differences. Count the storage cost of the choice.
Topic 5: Reading image values. Take-home: Count shades to see what an image contains. Change values or keep a region to suit the next task.
Topic 6: Choosing an image. Take-home: Start with the decision, then keep the spatial detail, levels, colour and timing it needs.

## 1. `images-as-signals` topic 0, cover, 1 min (ends at 1)
**Digitalisation of Images and Multidimensional Signals**
Labels: Simulated image
Screen: A dark workbench with a pale leaf built from 8 by 8 square tiles, including a dark hole inside the leaf.
Steps: Show the leaf on its bench with the tile borders hidden and a dark hole visible near its centre. > Bring up the tile boundaries from the top left, one row at a time, stopping when the whole leaf reads as a grid.
Data: Synthetic teaching image, leaf and hole. Rows 1–8, each read left to right: 16, 16, 16, 16, 16, 16, 16, 16 / 16, 16, 16, 144, 176, 16, 16, 16 / 16, 16, 144, 176, 208, 176, 16, 16 / 16, 144, 176, 16, 208, 208, 176, 16 / 16, 144, 176, 176, 208, 176, 144, 16 / 16, 16, 144, 176, 176, 144, 16, 16 / 16, 16, 16, 144, 144, 16, 16, 16 / 16, 16, 16, 16, 16, 16, 16, 16.
Why here: The leaf gives students one image they can follow from capture to a decision.
Talk: Point first to the hole, then to the squares around it. | Explain that the picture is a teaching simulation. | Ask what a computer would have to store to draw it again.

## 2. `route-through-imaging` topic 0, roadmap, 1 min (ends at 2)
**From a scene to a decision**
Text: Signal dimensions / Camera to grid / Ways to store colour / Image quality / Reading image values / Choosing an image
Screen: Blue panel with six tinted cards illustrated by stacked slices, a camera, three lamps, tiled curves, columns of squares and a rover.
Steps: On arrival place the blue panel and empty card positions along the main content line. > Bring in the six cards along the path from scene to decision, revealing each drawing and caption together. [Text 1] [Text 2] [Text 3] [Text 4] [Text 5] [Text 6]
Data: Illustration of the six topics.
Why here: The cards make the order visible so later outlines can show where each choice is made.
Talk: The first choice is what varies in the signal. | The camera, storage and analysis choices follow in order. | The applications return to the same choices in real jobs.

## 3. `why-images` topic 0, why, 1.5 min (ends at 3.5)
**Why should I learn about digital images?**
Text: An image is a table of numbers. / How finely we record it and how we treat the numbers decides what a person or a machine can still see. / Can copying change what a person reads?
Labels: Schematic / Scene / Stored values / Reader
Screen: A single diagram of a small scene moving through a row of number cells to an eye and a computer icon. Keep the cells unnumbered.
Steps: Show the scene at left beside a blank table, with both readers waiting beyond the table at right. > Copy the scene into filled cells and send matching blocks from the table toward the two readers. [Text 1] > Frame the table as their shared input and stop both readers there, leaving the next question underneath. [Text 2] [Text 3]
Data: E43 and E22 motivate the opening; diagram is a teaching schematic.
Why here: This picture gives the cases a common question about information that survives recording and processing.
Talk: The eye and the program both receive the stored image. | A table preserves some differences that were present in the scene. | We start with a copier because a wrong number can still look perfectly readable.

## 4. `scanner-numbers` topic 0, why, 1.5 min (ends at 5)
**A scanner changed a number on a building plan.**
Text: In 2013 a scan labelled the larger room 14 m² beside a room of about 22 m². / Pattern matching replaced image patches. Text recognition was off. / Check the stored image and its quality (3.3, 3.4). Can processing also help?
Labels: Schematic / Scanned plan
Screen: Outline two adjacent rooms without dimensions. Place the reported labels on the scan layer above a schematic pattern-matching tray.
Steps: Unfold the schematic scan and attach the reported labels to the two rooms, leaving the larger outline visibly larger. [Text 1] > Lift the larger room's number patch as a single image tile toward the pattern tray, then return it to the same position without showing an original number. [Text 2] > Frame both room labels and hold the reported scan state while the question appears. [Text 3]
Data: E43 example and E10 explanation of JBIG2 pattern matching.
Why here: The visible contradiction makes the integrity of an image patch matter before any discussion of storage.
Talk: Kriesel found the substitutions in Xerox WorkCentre scans. | Xerox described pattern matching as a way to reduce file size and announced a patch. | No accident was reported. The error was in the image patches. | Ask where a measurable benefit has been documented.

## 5. `screening-detection` topic 0, why, 1.5 min (ends at 6.5)
**AI-supported reading found more cancers in a Swedish trial.**
Text: Standard double reading found 5.0 cancers per 1,000 women. / Reading with AI support found 6.4 per 1,000. / Report: detection (3.6). Can AI work with any image it receives?
Labels: Schematic / Cancers per 1,000 women / Standard / AI support
Screen: Two horizontal bars on a shared zero-based axis from 0 to 7 cancers per 1,000 women, with labels at their ends.
Steps: Show the empty shared axis and set both bar origins at zero before displaying either trial result. > Extend the grey standard bar to 5.0 and pin its endpoint to the axis. [Text 1] > Extend the blue bar to 6.4 next to the first one and bracket their endpoint difference. [Text 2] > Hold both bars under the detection label and place the question below the scale. [Text 3]
Data: E22, Swedish MASAI trial, about 106,000 women, 2021–2022; schematic chart of reported rates.
Why here: A trial result shows the measurable gain possible when an image can support an added reading step.
Talk: Radiologists remained involved in both approaches. | These are detections per 1,000 women, so compare bar lengths from the same zero. | The study result here is detection, with no claim about fewer deaths.

## 6. `automatic-capture` topic 0, why, 1.75 min (ends at 8.25)
**Does AI make this unnecessary?**
Text: Phones and AI can choose capture settings. Some models learn from poor images. / In Thai clinics, an eye-screening AI rejected more than a fifth of the images for low quality. / Report: rejected inputs (3.4). What can a usable image tell us?
Labels: Schematic / Eye camera / Quality gate
Screen: A clinic camera at left sends thumbnail outlines to a quality gate. A separate strip shows a one-fifth mark and a bracket extending beyond it, with no endpoint.
Steps: Place the camera and gate on arrival, and light the camera's automatic-settings icon next to the first line. [Text 1] > Move schematic eye thumbnails toward the gate and turn a sample group aside while the bracket begins beyond one fifth. [Text 2] > Hold the rejected thumbnails at the gate and leave the accepted path open, with no invented repeat scan or outcome. [Text 3]
Data: E49, MIT Technology Review account of the Google Health clinic study; schematic gate and proportion.
Why here: The objection is plausible, and the clinic result shows why someone still has to judge whether input is usable.
Talk: Automation can choose resolution, exposure and format in everyday use. | Some models tolerate imperfect inputs when trained for them. | This system was built to reject unsuitable inputs, and nurses often worked in poor lighting. | A usable image can still measure a different quantity from the one we want.

## 7. `thermal-measurement-limit` topic 0, why, 1.5 min (ends at 9.75)
**A thermal image measures skin temperature.**
Text: The FDA warned that improper use can give inaccurate readings. / Correct use can measure skin surface temperature. A thermal image cannot diagnose COVID-19. / Limit: what the image measures (3.6.5).
Labels: Schematic / Skin surface / Recorded temperatures
Screen: A face outline at left, surface grid at centre and temperature table at right. Leave values blank because the alert reports no individual case.
Steps: Show the face outline and the instrument setup warning beside it, without drawing any patient or measured fever. [Text 1] > Trace the visible skin surface into the grid and carry its outlined cells across to the temperature table. [Text 2] > Draw a boundary around the table and stop the arrow there, leaving the type of measurement clear. [Text 3]
Data: E9, FDA public alert from March 2021; schematic surface, no patient measurement.
Why here: This limit ends the opening at the distinction between what a sensor records and what a decision needs.
Talk: The alert warns that improper use may give inaccurate temperatures. | Point to the surface: it is the quantity measured here. | To understand what a table can say, we first need to know what its addresses mean.

## 8. `dimensions-outline` topic 1, outline, 1 min (ends at 10.75)
**Signal dimensions**
Text: One address describes time. Two describe a place in a picture. Depth, time or wavelength can add another address.
Screen: Six roadmap cards on the blue panel, with the first card showing a clock, grid and stacked sheets. Set future cards to 40% opacity.
Steps: Show the first card at full strength with its clock visible. > Open the grid and fan the sheets behind it as the take-home line appears. [Text 1]
Data: Illustration of signal addresses.
Why here: The outline prepares students to count axes by asking what independently varies.
Talk: Start with the time axis from Part 2. | Turn attention to the address of a reading. | Follow that address when a sheet becomes a stack.

## 9. `find-the-address` topic 1, goal, 1.25 min (ends at 12)
**The address tells you where to find a reading.**
Text: Before comparing values, ask what you have to specify to find one.
Labels: Value / Address
Remember: Write down the coordinates that locate a reading before comparing its value.
Screen: A number chip lies between a closed clock card, a closed picture card and a closed stack card. Each card has an empty address field.
Steps: Put the lone chip on the screen with the three cards closed so the value is visible but cannot be located. > Slide the chip into the picture card and draw two guides to the address field, leaving the others closed for later. [Text 1] > Leave the value attached to the guides while the clock card moves to the front for the first case. [Remember]
Data: Illustration of reading addresses.
Why here: Starting from a lookup problem gives the dimensions topic a job to do.
Talk: A number can be a reading without a useful location. | A clock address is familiar from Part 2. | We will compare what you need to locate a reading in several forms of data.

## 10. `why-time-series` topic 1, why, 1.25 min (ends at 13.25)
**Why learn time series? InSight recorded Mars shaking.**
Text: InSight detected 1,319 marsquakes. / Records of ground motion over time helped researchers study the inside of Mars.
Labels: Schematic / InSight / Time
Screen: A stationary lander beside an unscaled horizontal time strip and a separate mission count tile.
Steps: Show the lander with its seismometer fixed on the ground, and open the time strip below it. > Sweep a cursor along the strip and attach the mission count above the lander. [Text 1] > Bracket the time strip and point toward a section drawing of Mars with unlabeled layers. [Text 2]
Data: E34, NASA JPL education account; diagram carries no measured quake waveform.
Why here: A motion record makes time an address students already know how to read.
Talk: The count is for the mission. | The ground motion changed as each event passed. | The time record contributed to the interior studies alongside other methods.

## 11. `clock-cards` topic 1, analogy, 1.25 min (ends at 14.5)
**The same bell can sound different at different times.**
Labels: Same bell / Earlier / Later
Remember: A time series keeps a reading and the time at which it was taken.
Screen: A bell at left, with a horizontal line of clock-face cards to its right and different-size rings above the cards.
Steps: Keep the bell on a fixed hook and show three blank clock slots in a left-to-right line. > Turn over each clock card in order and move a ring of the matching size over that card. > Clip each ring to its own clock card, then move the line away from the bell as one record. [Remember]
Data: Illustration of readings tied to clock times.
Why here: The bell is a fixed measurement location, ring size is the reading and a clock card is its address.
Talk: The clock tells us when, while the ring size tells us how much. | The drawing represents size without sound. | Measurement times can be much closer together than the clock cards suggest.

## 12. `one-time-address` topic 1, definition, 1.75 min (ends at 16.25)
**A time series gives a value at each recorded time.**
Text: Here x(t) is displacement in mm at time t in seconds. / At t = 1 s, x(1) = 4 mm.
Labels: Simulation / Time (s) / Displacement (mm)
Remember: One independent time coordinate locates each reading.
Screen: Stems at times 0, 1 and 2 s with heights 0, 4 and 2 mm on axes from 0–2 s and 0–4 mm.
Steps: Put down the horizontal seconds axis and vertical displacement axis, then set the first stem at zero. [Text 1] > Raise the stems at 1 and 2 s, each straight up from its own time tick. > Lift the 1 s tick and its 4 mm height into x(1) = 4 mm, then place a ring back around the stem tip. [Text 2] [Remember]
Data: Synthetic three-sample displacement: 0, 4, 2 mm at 0, 1, 2 s.
Why here: Reading a single coordinate recovers the Part 2 habit that the next slide extends.
Talk: Recall sampling, sampling interval, quantisation, bit depth and aliasing from Part 2. | The axis is the address. Amplitude is the value at the address. | An image replaces the single time address with two space addresses.

## 13. `why-flat-picture` topic 1, why, 1.25 min (ends at 17.5)
**Why learn 2-D images? A computer stored a baby picture.**
Text: NIST describes a 1957 digital image made on a computer. / A 5 by 5 cm picture became a grid 176 by 176 entries wide and high.
Labels: Schematic / Original picture format / Computer grid
Screen: Square paper outline at left and a square lattice at right. Use blank paper with a baby-picture icon and no replica of the original.
Steps: Set the square sheet at left and open a square destination at right on the same centre line. [Text 1] > Sweep a cursor across the grid and down one row, then attach the 176 labels to the two edges. [Text 2]
Data: E53, NIST anniversary page; schematic of the reported dimensions.
Why here: The example shows what converting one still picture to two addresses meant in an early computer.
Talk: Point across, then down, because each direction has its own count. | The centimetres describe the picture size. | The grid size tells how many entries the computer stores in each direction.

## 14. `stadium-cards` topic 1, analogy, 1.5 min (ends at 19)
**Numbered seats tell each fan where to hold a card.**
Labels: Row 4 / Seat 4
Remember: One pixel has two addresses in a still image, and its shade is the value stored there.
Screen: A stadium block of four rows of four seats in perspective above a front view showing the cards as a pale motif with one dark square.
Steps: Show numbered entrances beside four rows with four seats each, with the card faces lowered. > Trace row 4 along its aisle, then move to seat 4 within that row as the fan turns up a dark card. > Raise the other cards and lower the viewpoint until only the square card faces are visible. [Remember]
Data: Illustration using a stadium seating plan.
Why here: A row and seat are the two addresses, each card is one pixel, and its shade is the stored value.
Talk: The two labels take you to one place. | Two fans may hold the same shade while sitting at different addresses. | Real sensors gather light and have no people choosing cards.

## 15. `pixel-address` topic 1, definition, 1.5 min (ends at 20.5)
**A pixel is one picture element in a grid.**
Text: In this picture each pixel holds one shade. / Row 4, column 4 holds 16.
Labels: Simulation / Row / Column
Remember: A two-dimensional image uses row and column coordinates to locate each pixel.
Screen: Running leaf grid numbered 1–8 down and 1–8 across; r4c4 is the dark hole, with a blank address tag to the right.
Steps: Bring up the grid lines on the simulated leaf and trace down the left edge, where the row numbers sit. [Text 1] > Trace across the top edge and slide the fourth column marker down to meet the fourth row guide. > Move a copy of 16 from the intersection into the address tag and pin the tag at the hole. [Text 2] [Remember]
Data: Synthetic running leaf, first recorded on images-as-signals.
Why here: Crossing guides distinguish the address of a grid cell from the value written in it.
Talk: Use row first throughout this lecture. | The hole and bench can carry the same shade at different addresses. | Now imagine several pictures at different depths.

## 16. `leaf-values-in-space` topic 1, signal, 1.25 min (ends at 21.75)
**Two walks through an image can give different sequences.**
Text: From the hole, one step right gives 208. One step down gives 176.
Labels: Simulation / Row walk / Column walk
Remember: An image can change along either spatial axis, even when recorded at one instant.
Screen: Leaf grid and two short directed guides starting at r4c4. A lower strip shows two empty pairs of code tags.
Steps: Light the 16 at the shared starting point and extend one guide horizontally while keeping its row number fixed. > Extend the other guide vertically while keeping its column number fixed, then transfer both ending codes into their pairs. [Text 1] > Return the two tags to their separate destinations and show how both are one grid step from the hole. [Remember]
Data: Synthetic running leaf at r4c4, r4c5 and r5c4.
Why here: The two traversals show two independent ways an image signal can change.
Talk: We are walking through a still picture. | The picture itself is not changing in time. | A volume adds another direction to this lookup.

## 17. `why-volume` topic 1, why, 1.5 min (ends at 23.25)
**Why learn volumes? Fewer people died of lung cancer after CT screening.**
Text: In a US trial, lung-cancer deaths per 100,000 person-years were 247 with low-dose CT and 309 with radiography. / 96.4% of positive CT screens were false positives.
Labels: Schematic / CT / Radiography / Death rate
Screen: An unscaled scan stack and flat radiograph at left, with two bars on a shared 0–320 deaths per 100,000 person-years ruler and a false-positive card.
Steps: Fan out schematic CT slices beside one radiograph sheet while the two bars wait at the shared zero. > Extend the bars to 247 and 309, keeping each aligned with its group label and the rate axis. [Text 1] > Open the separate positive-screen card at 96.4% and keep it apart from the death-rate scale. [Text 2]
Data: E1, NLST abstract and results; schematic modality images and chart of reported rates.
Why here: The comparison motivates asking what a stack can represent, with the trial caveats present.
Talk: Person-years account for the amount of follow-up. | False positives are counted among positive CT screens. | The trial compares modalities. Connecting the result to depth information is our teaching interpretation.

## 18. `layered-sandwich` topic 1, analogy, 1.5 min (ends at 24.75)
**Two matching spots can sit in different layers.**
Labels: Top layer / Lower layer
Remember: A volume needs a depth address as well as a row and column.
Screen: A stack of two transparent lunch trays carrying square paper tiles, with a pale tile on the top and dark tile directly underneath.
Steps: Look down on the aligned trays and leave their layer tags tucked behind them at first. > Lift the top tray straight upward, exposing the dark tile that shared its row and column. > Slide a depth tag beside each tray and trace both positions without moving them sideways. [Remember]
Data: Illustration with two layers and two tile shades.
Why here: A tray is a slice, tile position gives two addresses, layer gives depth and shade is the value.
Talk: From above, one mark can hide the other. | Separate layers preserve both addresses. | A scanner measures material properties rather than collecting physical trays.

## 19. `voxel-address` topic 1, definition, 1.5 min (ends at 26.25)
**A voxel is one volume element in a 3-D grid.**
Text: Two layers with 2 rows and 2 columns each give 2 × 2 × 2 = 8 voxels.
Labels: Rows / Columns / Layers
Remember: A voxel stores a value for a small region of space in three dimensions.
Screen: An exploded 2 by 2 by 2 block with a one-cube gap between the upper and lower layers.
Steps: Show both layers as separate four-cube sheets and edge-label rows, columns and layers without a total. > Lift the three 2 tags into the multiplication line in space-axis order, then land the 8 on the restacked cube. [Text 1] > Outline one front top cube and show a three-part address with one guide per axis. [Remember]
Data: Synthetic 2 by 2 by 2 teaching grid.
Why here: Counting alongside one selected address links storage to the idea of depth.
Talk: Voxel is short for volume element. | Physical volume depends on the size of a cell in each direction. | Successive video images also form a stack, but their third address has different units.

## 20. `why-video-time` topic 1, why, 1.5 min (ends at 27.75)
**Why learn video over time? A vehicle dropped its tracking history.**
Text: In the 2018 Tempe crash, the test vehicle detected the pedestrian 5.6 s before impact. / When the object class changed, the system dropped its earlier tracking history.
Labels: Schematic / First detection / Impact time / Class changed
Screen: A relative time line with endpoints −5.6 s and 0. A separate inset shows the tracking-history rule without a reconstructed sequence.
Steps: Extend a bracket from the first detection tick to the impact tick, with no collision image or motion reenactment. [Text 1] > In the inset, change a generic class tag and disconnect its link to the preceding history strip. [Text 2] > Hold the bracket and the disconnected strip beside each other without suggesting a single cause.
Data: E2, NTSB summary and §1.5.5; schematic timing ruler and tracking rule.
Why here: This case gives a concrete reason to keep observations linked across time.
Talk: The distracted operator was the probable cause named by NTSB. | The system used radar, lidar and a camera. | The link to video is our teaching point about using a sequence of observations.

## 21. `flipbook-pages` topic 1, analogy, 1.25 min (ends at 29)
**A flipbook keeps the pages in time order.**
Labels: Page order / Moving mark
Remember: Video locates a reading by row, column and time.
Screen: Three illustrated flipbook pages with the same square mark at left, centre and right, plus a binding at the top.
Steps: Leave the pages fanned below the binding so the position of the square can be seen on each page. > Flip the pages in order in the same viewing window and follow the square from left to right. > Swap the last two pages and replay, keeping each drawing intact as the apparent motion changes. [Remember]
Data: Illustration of ordered pictures.
Why here: The drawings are frames, the binding order is time and the square position is measured within each frame.
Talk: The same pages can imply different motion if ordered wrongly. | A camera records scene changes directly instead of drawing them. | A steady flipping speed lets us define the number of frames per second.

## 22. `frames-per-second` topic 1, definition, 1.75 min (ends at 30.75)
**Frame rate counts frames recorded per second.**
Text: f = N ÷ T. N is frame count over T seconds. / 4 frames ÷ 2 s = 2 frames/s.
Labels: Simulation / Time (s)
Remember: At 2 frames/s with regular capture, each frame is half a second after the previous one.
Screen: Four picture cards above a 0–2 s ruler with the capture marks at 0, 0.5, 1 and 1.5 s. The 2 s endpoint is open.
Steps: Sweep the ruler cursor across the two-second window, dropping a picture at each of its four capture marks. > Copy the card count and window duration to the numerator and denominator respectively. [Text 1] > Return the 2 frames/s result to the ruler and bracket the half-second spacing between neighbouring cards. [Text 2] [Remember]
Data: Synthetic sequence, four evenly spaced frames in [0, 2) seconds.
Why here: The fixed window keeps students from counting one extra picture at the endpoint.
Talk: Read the units as frames per second. | Each frame still has its own two space axes. | This rate is low so we can inspect the frame positions by eye.

## 23. `follow-the-frame-address` topic 1, signal, 1.5 min (ends at 32.25)
**One picture address can change across video frames.**
Text: At 2 frames/s, a fixed location is read every 0.5 s in this sequence. / The moving mark reaches it in the third frame.
Labels: Simulation / Frame times (s) / Fixed location
Remember: Fix a space address and follow it across frames to extract a time series.
Screen: Four three-cell picture strips above the 0–2 s ruler. Show a dark mark in cell 1, then 2, then 3, then absent. Mark cell 3 with a thin border.
Steps: Advance through frame times 0, 0.5, 1 and 1.5 on the ruler while locking the address border in the same cell. [Text 1] > Copy the selected cell from each frame into a time-ordered strip and match the dark sample to the third position. [Text 2] > Hold the fixed location guides on all four frames while tracing the one pulse in the new strip. [Remember]
Data: Synthetic four-frame signal with the dark mark in cells 1, 2, 3 and then absent.
Why here: A time trace taken from one address ties image coordinates and frame order together visibly.
Talk: The mark changed location across the image. | At the chosen address the value changed only when the mark arrived. | Changing frame rate would alter the time between observations.

## 24. `why-wavelength` topic 1, why, 1.25 min (ends at 33.5)
**Why learn wavelength bands? Infrared makes vegetation stand out.**
Text: USGS explains that vigorous, dense vegetation appears intense red in colour-infrared aerial photos. / Less vigorous vegetation can appear lighter or shift colour.
Labels: Schematic / Dense vegetation / Less vigorous vegetation
Screen: A diagram of a colour-infrared image with two outlined vegetation patches under a camera icon.
Steps: Show the outlined camera view and fill one vegetation patch with intense red, keeping the USGS attribution visible. [Text 1] > Fill the second patch with a lighter red and attach its label directly beside it. [Text 2] > Hold the two patch appearances as guidance examples without assigning health scores to them.
Data: E3, USGS colour-infrared photography explanation; schematic colour swatches.
Why here: One mapping from infrared to display colour gives students a reason to look beyond visible wavelengths.
Talk: Red is a display choice in this product. | It uses three broad bands. | The case illustrates broad bands and does not use a hyperspectral instrument.

## 25. `coloured-windows` topic 1, analogy, 1.5 min (ends at 35)
**Different windows pass different parts of the light.**
Labels: Wide windows / Narrow windows
Remember: Separate wavelength ranges can show different features of the same scene.
Screen: A paper rainbow behind a shutter board, with three broad slots above and a second row of closely packed narrow slots below.
Steps: Keep the rainbow fixed and close both rows of shutters on arrival so their widths remain visible. > Open the three wide shutters together and leave separated wide patches of the same rainbow visible. > Open the lower row from left to right and trace the many narrow adjacent patches. [Remember]
Data: Illustration of wavelength ranges using a rainbow strip.
Why here: Slot position maps to wavelength, width to a band and each row to a way of dividing the incoming light.
Talk: A real band can extend beyond the visible rainbow. | The slot edges are sharper than real sensor responses. | Each selected range can have a picture of the same place.

## 26. `wavelength-range` topic 1, definition, 1.5 min (ends at 36.5)
**A spectral band is a selected range of wavelengths.**
Text: A band from 500 to 550 nm is 50 nm wide. / Width is the upper edge minus the lower edge.
Labels: Wavelength (nm) / Example band
Remember: Band width describes the span of wavelengths included in one measurement.
Screen: Horizontal 450–600 nm axis with a blue strip over 500–550 nm and an empty bracket above it.
Steps: Sweep the axis and lower the blue strip into place with both endpoints directly over their ticks. > Extend the bracket from 500 to 550 and transfer its endpoints into the subtraction 550 − 500. [Text 1] [Text 2] > Return the 50 nm width to the bracket and keep the endpoint ticks visible beneath it. [Remember]
Data: Synthetic idealised 500–550 nm band.
Why here: Endpoints make the difference between a single wavelength and a recorded range visible.
Talk: A nanometre is a unit of wavelength length. | The slide models a band with clear edges. | Make one image for each band across the same rows and columns.

## 27. `multispectral-planes` topic 1, definition, 1.5 min (ends at 38)
**Multispectral data record several separate spectral bands.**
Text: Three bands give three values at each image position.
Labels: Band A / Band B / Band C
Remember: Several spectral measurements can share one image position.
Screen: Three aligned square planes above three widely spaced broad strips on a wavelength ruler, with one common image position marked.
Steps: Slide the three broad strips to separate positions under the wavelength ruler, then raise one matching plane above each. > Send a guide through the same position in all planes and put the three readings next to that guide. [Text 1] > Keep the image positions aligned while the wavelength markers remain separately labelled below. [Remember]
Data: Schematic of three broad, separated bands.
Why here: Students see that a band adds a value at the same place, with no change in depth or time.
Talk: Broad is common, and instruments can choose different bands. | A band may sit outside visible light. | Next compare the layout when many narrow bands are packed together.

## 28. `hyperspectral-planes` topic 1, definition, 1.5 min (ends at 39.5)
**Hyperspectral data use many narrow, adjacent spectral bands.**
Text: Each position has a detailed set of readings across wavelength. / There are often hundreds of bands.
Labels: Wavelength / Same image position
Remember: Hyperspectral data preserve finer changes with wavelength by using many narrow bands.
Screen: A fan of closely spaced image planes tied to narrow adjacent strips on a horizontal wavelength ruler.
Steps: Unfold the narrow strips along the wavelength ruler, starting at the short-wavelength side and leaving their edges visible. > Drop a vertical guide through the same location on the growing stack and move each reading to its wavelength slot. [Text 1] > Extend an ellipsis between the last shown planes so the drawing does not suggest a fixed band count. [Text 2] [Remember]
Data: Schematic many-band stack, no instrument measurements.
Why here: The dense sequence shows how sampling wavelength changes what can be compared at one place.
Talk: There is no universal cutoff illustrated here. | Narrow, adjacent ranges let us see finer changes across wavelength. | All planes still share the same two space axes.

## 29. `address-labels-matter` topic 1, limits, 1.25 min (ends at 40.75)
**A stack needs labels to tell you what varies.**
Text: Slice, time and wavelength can all produce stacks. Their third addresses answer different questions.
Labels: Depth / Time / Wavelength
Remember: The units and labels tell you what an extra axis represents.
Screen: Three matching unlabelled stacks. Under each one is a concealed ruler, marked respectively in mm, s or nm.
Steps: Set down three identical stacks and trace the same row and column through each one without naming the extra axis. > Slide out the three distinct rulers and connect each ruler to the corresponding stack edge. [Text 1] > Keep the three different unit labels beside their third axes as all stacks turn to face forward. [Remember]
Data: Illustration of coordinate metadata.
Why here: Students need to see why the shape of a stored array alone cannot say which physical quantity varies.
Talk: A CT stack varies with position in depth. | A video stack varies with time. | A wavelength stack varies with spectral band.

## 30. `camera-outline` topic 2, outline, 1 min (ends at 41.75)
**Camera to grid**
Text: A sensor collects light at many positions. Readout sends the readings onward. The converter chooses the stored levels.
Screen: Six roadmap cards on blue with a highlighted camera card containing a lens, sensor and four-step shade strip. Future cards sit at 40%.
Steps: Show the camera card beside the completed dimensions card. > Open its lens view and move the bright spot from sensor to shade strip as the takeaway comes in. [Text 1]
Data: Illustration of acquisition.
Why here: The outline ties the physical collection step to the table students have just met.
Talk: A camera needs a way to collect light. | It also needs to read it out and assign numbers. | We can change those choices separately.

## 31. `why-camera-sensor` topic 2, why, 1 min (ends at 42.75)
**Why learn camera sensors? Light could be recorded electronically.**
Text: The 2009 physics Nobel Prize recognised the CCD sensor, invented in 1969. / It made electronic capture of light possible in place of film.
Labels: Schematic / Incoming light / Electronic sensor
Screen: A camera cross-section with the lens at left and an electronic sensing plane at the back, beside a dated prize card.
Steps: Place a 1969 card against the sensor drawing and open the 2009 prize card above it. [Text 1] > Follow incoming light through the lens to the detector plane and highlight the electronic output connection. [Text 2]
Data: E45, Nobel physics prize press release; schematic camera.
Why here: Changing the recording material is the reason to look at the physical sensor before its output.
Talk: The award was shared and the sensor received half the prize. | Its inventors were Willard Boyle and George Smith. | We now look at the little collectors that make an electronic image possible.

## 32. `rain-buckets` topic 2, analogy, 1.5 min (ends at 44.25)
**Buckets collect different amounts during the same shower.**
Labels: Same time / More rain / Less rain
Remember: During a fixed exposure, more light can give a higher reading at that position.
Screen: Four identical buckets with graduated sides under a shower cloud. Draw more drops over the two middle buckets than over the outer ones.
Steps: Begin with all four identical buckets empty and a single timer waiting next to the cloud. > Start the timer and let more drops reach the middle buckets for the same duration. > Stop rain everywhere at once and mark each fill line at the side of its bucket. [Remember]
Data: Illustration of light collection.
Why here: The bucket is a photosite, drops are incoming light, collection time is exposure and water level maps to the pixel intensity after readout.
Talk: Compare buckets only after the same exposure time. | A sensor converts incoming light to charge, and electronics convert that to a code. | Actual sensors have limits and need not respond like an ideal bucket.

## 33. `photosite-collector` topic 2, definition, 1.5 min (ends at 45.75)
**A photosite is a light-sensitive location on a sensor.**
Text: Light produces charge during an exposure. The camera reads the charge as a signal.
Labels: Lens / Sensor / Collected charge
Remember: A photosite converts light at one sensor location into a charge that electronics can read.
Screen: Lens cross-section on the left, a four-cell sensor inset at right and charge bars below the cells.
Steps: Show four empty wells beneath the sensor inset while a shutter line blocks the light at the lens. > Open the shutter and let light spots reach the four locations as the charge bars grow below them. [Text 1] > Close the shutter and connect the highlighted well to the readout arrow, keeping its charge level visible. [Remember]
Data: Illustration of a general sensor; bars show relative levels.
Why here: Connecting the charge bars to one screen location makes the sensor element distinct from the stored image element.
Talk: A photosite physically collects charge. | A pixel is a position in the output picture. | The camera still needs a route for reading the charge.

## 34. `why-charge-readout` topic 2, why, 1.25 min (ends at 47)
**Why learn about readout? Phone cameras needed lower power.**
Text: NASA describes moving charge to a shared amplifier in CCD sensors. / CMOS designs read signals at individual sites, helping make small, low-power phone cameras possible.
Labels: Schematic / Shared output / Local readout
Screen: Two rows of four sensor cells, one feeding a shared amplifier at the edge and the other showing local amplifier symbols.
Steps: Trace charge along the upper row to the shared amplifier, keeping the path visible beside the cells. [Text 1] > Trace a short signal path out of each lower cell and connect that row to a phone silhouette. [Text 2]
Data: E48, NASA Spinoff description of the two readout architectures.
Why here: The two paths show why the choice matters in a device with limited power and space.
Talk: The source describes work at JPL in the 1990s. | Both kinds start by collecting charge from light. | Look for where amplification occurs before we put names on the two diagrams.

## 35. `buckets-to-taps` topic 2, analogy, 1.5 min (ends at 48.5)
**Water can move to one tap or leave by each bucket’s tap.**
Labels: Shared tap / One tap per bucket
Remember: The amplifier can serve a shared charge path or sit at each sensing location.
Screen: Two identical three-bucket benches. The upper bench has transfer chutes and one tap at the right. The lower bench has a tap under each bucket.
Steps: Show the same three amounts in both benches and keep all measuring cups empty at the start. > Follow the first bench's amounts one by one through its chutes to the cup beside the shared tap. > Open the three lower taps into separate cups and trace the much shorter paths from each bucket. [Remember]
Data: Illustration of two charge-readout layouts.
Why here: Buckets are sensor locations, water is charge, chutes are charge transfers and tap position is where amplification occurs.
Talk: Keep each upper amount separate during transfer so students do not see it being added. | The taps represent architecture rather than the electrical action of an amplifier. | Individual paths can still share circuits further downstream.

## 36. `ccd-readout` topic 2, definition, 1.5 min (ends at 50)
**A CCD shifts charge to a shared output amplifier.**
Text: CCD means charge-coupled device. One or a few outputs read the charge packets.
Labels: Charge packet / Shared amplifier
Remember: Charge moves between CCD sites before reaching their shared readout.
Screen: A four-cell strip with distinct named packet shapes and a single triangular amplifier on its right.
Steps: Show the separate charge packets held in the four wells, with the output triangle waiting beyond the last one. > Move the packets one well to the right at each clock beat until each crosses the amplifier in order. [Text 1] > Highlight the common output path with a bracket covering the four packet readings. [Remember]
Data: Schematic of a one-output CCD example.
Why here: Following packets one at a time shows what shared readout actually means.
Talk: The packets move physically as charge. | Some CCD designs use a few outputs. | The next design changes where the signal is first amplified.

## 37. `cmos-readout` topic 2, definition, 1.5 min (ends at 51.5)
**A CMOS sensor can amplify the signal at each photosite.**
Text: In a typical active CMOS sensor, each site has its own amplifier. A selected row sends readings onward.
Labels: Site amplifier / Row selection
Remember: In a typical CMOS camera the signal is amplified locally before it travels along the readout lines.
Screen: A two-row grid with one small amplifier drawn inside each cell and shared lines below the columns.
Steps: Show the same charge packet shapes from the preceding slide, now framed beside an amplifier inside each cell. > Select the top row and trace the signal from each local amplifier to the line below its column. [Text 1] > Move row selection down and repeat the short paths while leaving the sensors in place. [Remember]
Data: Schematic active CMOS pixel readout.
Why here: Matched diagrams let students locate the structural difference before comparing devices.
Talk: CMOS stands for complementary metal-oxide-semiconductor. | Most modern cameras use CMOS. | Local amplification can still be followed by shared readout electronics.

## 38. `why-space-sampling` topic 2, why, 1.5 min (ends at 53)
**Why learn image sampling? An X-ray grid can leave false stripes.**
Text: In computed radiography, fine anti-scatter grid lines can be sampled as wider false stripes. / The wider pattern comes from the recording process.
Labels: Schematic / Fine grid / False stripes
Screen: Two strips above a neutral radiograph outline, with closely spaced grid lines in one and a broader wavy pattern in the other.
Steps: Show the fine anti-scatter grid across the schematic detector, with the output strip still empty below it. > Lower a separated row of sampling marks across the grid, then reveal broad bands in the output strip. [Text 1] > Trace the stripe pattern backward to the grid and leave the patient outline plain. [Text 2]
Data: E51, introduction and theory; schematic pattern, no patient record.
Why here: The false pattern shows that sampling can introduce a visible feature even when the detector follows its grid.
Talk: An anti-scatter grid is part of the imaging system. | The false stripe is called moiré. | No wrong diagnosis is reported. Think back to aliasing in Part 2.

## 39. `two-fences` topic 2, analogy, 1.5 min (ends at 54.5)
**Two fences can make a wider pattern appear.**
Labels: Front gaps / Rear pickets / Wide bands
Remember: Widely spaced readings of a fine pattern can show a new pattern that was absent from the scene.
Screen: A front fence with widely spaced narrow gaps, over a second fence with nearly matching but finer vertical pickets.
Steps: Show the rear fence evenly lit, with its regular fine spacing visible all the way across the frame. > Slide the front fence into place and block most of the rear pickets from view. > Move the rear fence sideways slightly and follow the slow shift of the wider bright and dark bands. [Remember]
Data: Illustration of moiré from two repeating patterns.
Why here: The front gaps represent sampling locations, rear pickets are fine scene detail and the broad bands represent a false slow pattern.
Talk: You can see a broad band though each fence is fine and regular. | Slits select along one direction. An image sensor samples both directions. | A real photosite collects over its area instead of seeing through a perfect slit.

## 40. `sampling-leaf-grid` topic 2, definition, 1.75 min (ends at 56.25)
**Image sampling records a scene on a grid of positions.**
Text: 8 rows × 8 columns = 64 samples. / Keeping every other row and column gives 4 × 4 = 16 samples.
Labels: Simulation / Full grid / Odd rows and columns
Remember: Coarser sampling keeps fewer positions and can miss a feature between them.
Screen: Running leaf on a numbered grid at left, with an empty 4 by 4 output at right.
Steps: Trace row and column guides on the full grid and move their counts into the multiplication, then label the grid 64. [Text 1] > Dim even rows and columns, then copy only the surviving intersections into the smaller grid from top left to bottom right. [Text 2] > Point to the missing row 4, column 4 address and put the 16 tag over the smaller grid. [Remember]
Data: Synthetic running leaf; retain source rows and columns 1, 3, 5, 7.
Why here: Picking sites on the actual leaf connects spatial selection to the loss of its particular hole sample.
Talk: This is point selection with no averaging. | The dark hole lay at an even row and an even column. | Changing which sites we read can change which picture details survive.

## 41. `why-camera-detail` topic 2, why, 1.5 min (ends at 57.75)
**Why learn spatial resolution? Fire maps record different ground detail.**
Text: NASA’s fire maps use data at 30 m, 375 m or 1 km. / Landsat’s 30 m data cover a strip 185 km wide. The coarser sensors cover wider areas about once a day.
Labels: Schematic / Landsat OLI / VIIRS / MODIS
Screen: Three ground-scale bars and a separate strip labelled 185 km swath. Use no flame counts or invented map detections.
Steps: Show a schematic map frame and place the three sensor names one above the other beside an empty distance ruler. > Grow the three bars to 30 m, 375 m and 1 km with the exact amounts written alongside. [Text 1] > Move the 185 km swath strip under Landsat and bracket wider daily coverage beside the other two labels. [Text 2]
Data: E31, NASA FIRMS 2022 comparison; schematic coverage strip.
Why here: The example separates ground detail per sample from coverage, so smaller ground cells have a concrete meaning.
Talk: The bars describe sampling scale. | A swath is the width observed on a pass. | Smaller cells and more frequent wide-area coverage can be competing goals.

## 42. `mosaic-tile-detail` topic 2, analogy, 1.5 min (ends at 59.25)
**Large tiles can hide a small gap in a mosaic.**
Labels: Fine tiles / Large tiles
Remember: Smaller ground areas per pixel provide room to represent finer detail.
Screen: Two equal-size panels showing the same drawn leaf-shaped mosaic and a small gap. One panel has small tiles, one has bigger tiles.
Steps: Show a leaf pattern with a small dark gap marked on an outline behind both equal-area mosaic panels. > Lay small tiles across the first panel and place a separate dark tile over the gap. > Lay bigger tiles across the second panel and show the gap sharing one tile with its surroundings. [Remember]
Data: Illustration of fixed area, different tile size.
Why here: Tile size corresponds to the object area per pixel, panel size to field of view and the gap to a feature.
Talk: The tile maker can place tiles deliberately; a sensor grid might miss a feature by alignment. | Large blocks can be quite visible when enlarged. | Keep the physical area fixed when comparing the scale.

## 43. `detail-at-capture` topic 2, definition, 1.75 min (ends at 61)
**Spatial resolution describes the detail a camera can separate.**
Text: Sampling scale d = W ÷ N. W is object width in view and N is pixel count across it. / 16 mm ÷ 8 = 2 mm/pixel.
Labels: Simulation / Object width W / Grid count N
Remember: At the same field width, more samples reduce the object distance represented by each pixel.
Screen: Running leaf in an object-plane diagram with an eight-column grid and a ruler from 0 to 16 mm.
Steps: Place the leaf over the object ruler and sweep a width bracket from zero to 16 mm without changing the picture size. > Count the eight columns across the same bracket and insert W and N into the fraction with their names. [Text 1] > Drop the 2 mm/pixel result onto one cell-width bracket and keep the larger 16 mm span visible. [Text 2] [Remember]
Data: Synthetic 16 mm field width across the eight-column leaf.
Why here: The physical ruler translates the camera grid to the object and supports later task-based selection.
Talk: This is object-plane sampling scale, a useful measure for capture. | Lens blur can make true separable detail worse. | Topic 4 will choose the scale based on the size of a feature.

## 44. `why-stored-intensity` topic 2, why, 1.25 min (ends at 62.25)
**Why learn pixel intensity? Landsat codes can be calibrated.**
Text: USGS supplies coefficients for converting Landsat Level-1 numbers to top-of-atmosphere radiance. / The coefficients are specific to the spectral band.
Labels: Schematic / Stored number / Band coefficients / Radiance
Screen: A single Landsat data tile, metadata sheet and radiance output box arranged along a horizontal line.
Steps: Lift one unnumbered tile from the Level-1 strip and move it toward the conversion box beside the metadata page. [Text 1] > Link the selected band to its own metadata row, then connect both inputs to the radiance output. [Text 2]
Data: E4, USGS Level-1 use guide; schematic conversion.
Why here: The metadata sheet shows why a code is worth preserving and why its scale must travel with it.
Talk: Radiance describes light reaching the instrument from a direction. | The USGS conversion multiplies a code by a band factor and adds a band offset. | Our leaf uses teaching codes so those coefficients do not apply.

## 45. `intensity-code` topic 2, definition, 1.25 min (ends at 63.5)
**Pixel intensity is the stored code for a light level.**
Text: The leaf uses grey codes from 0 to 255. / The hole stores 16. A nearby lighter patch stores 208.
Labels: Simulation / Darker code / Lighter code
Remember: Under this grey scale, larger codes display as lighter shades.
Screen: Leaf region around r4c4 and r4c5 against a grey ruler from 0 to 255 with ticks at 16 and 208.
Steps: Draw the ruler below the two adjacent cells and reveal its endpoints while keeping the two codes hidden above. [Text 1] > Copy the hole's 16 to its ruler position, then move the neighbouring 208 to the right as its cell lightens. [Text 2] > Return small copies of both codes above their cells, leaving both ruler marks visible. [Remember]
Data: Synthetic leaf r4c4 and r4c5, 16 and 208 respectively.
Why here: A code scale names the quantity students see in the leaf without equating it with physical radiance.
Talk: The values are stored shade codes for this teaching image. | A calibrated image can add a physical conversion. | Our next job is to choose how many distinct codes the converter can assign.

## 46. `why-grey-groups` topic 2, why, 1.25 min (ends at 64.75)
**Why learn quantisation? CT measurements changed with grey grouping.**
Text: A liver tumour CT study found that 70 of 107 calculated image features were correlated with the number of grey levels.
Labels: Schematic / Grey-level setting / 70 of 107 features
Screen: Place a neutral CT icon at left, a set of unlabeled level chips in the middle and a 107-count strip at right.
Steps: Show the CT icon held fixed while bundles of level chips move to the calculation panel with no invented parameter values. > Highlight the reported 70 portion on a strip of total length 107, leaving the type of association labelled. [Text 1]
Data: E15, methods and results, 2021; schematic graphic of the reported count.
Why here: The example makes code grouping relevant beyond how a picture looks on a screen.
Talk: An image feature is a calculated number used to describe an image. | This result is a correlation in one study. | The study didn't show that all features change in the same way.

## 47. `paint-pot-greys` topic 2, analogy, 1.5 min (ends at 66.25)
**A short paint set makes some shades share a pot.**
Labels: Original swatches / Four pots
Remember: With fewer available codes, different input shades can receive the same stored value.
Screen: A smooth grey swatch strip, with four equally wide selection zones leading down into four numbered paint pots.
Steps: Lay the strip above the bench with its many shades visible and bring two nearly matching swatches to the front. > Open the four pots and slide the two swatches down from the same selection zone toward one pot. > Stamp the same paint shade onto both swatch positions and leave their originals visible above. [Remember]
Data: Illustration of grouping shades into available choices.
Why here: Original swatches are input values, zones are code intervals, the pots are available codes and matching paint marks show lost distinctions.
Talk: Real converters assign codes electronically. | The available paint choices are deliberately few. | The numbers next will make the interval boundaries explicit.

## 48. `quantise-leaf` topic 2, definition, 2 min (ends at 68.25)
**Quantisation assigns each reading to a discrete code.**
Text: Use input interval [0, 256) and four equal bins. Each bin is 64 units wide. / 144 and 176 both land in bin 2.
Labels: Simulation / Input code / Bin 0–3
Remember: Quantisation can make two different levels share one code even when both image positions are kept.
Screen: A 0–256 ruler with boundaries 0, 64, 128, 192, 256 and a marker for each of the four leaf shades.
Steps: Build four equal intervals on the ruler, then move the total width 256 and bin count 4 into 256 ÷ 4 = 64. [Text 1] > Drop 144 and 176 into the third interval and show both leaving with the code 2. [Text 2] > Drop 16 into bin 0 and 208 into bin 3, leaving the empty bin 1 outlined. [Remember]
Data: Synthetic running leaf requantised to four bins, using lower inclusive and upper exclusive edges.
Why here: Moving actual shades into bins separates value grouping from selecting which positions to record.
Talk: This demonstration groups already stored shades; a camera can quantise an analogue voltage. | Bins are numbered from zero. | With this convention 255 is the largest input code and 256 is the excluded upper boundary.

## 49. `why-level-count` topic 2, why, 1.25 min (ends at 69.5)
**Why learn bit depth? Landsat records subtler surface differences.**
Text: NASA says Landsat 8 OLI collects 12-bit data to detect subtler surface detail. / Landsat 7 ETM+ collected 8-bit data.
Labels: Schematic / Landsat 8 OLI / Landsat 7 ETM+
Screen: Two instrument nameplates and two equal-length range strips, with a denser graduation pattern for the first.
Steps: Slide the 12-bit tag onto the first instrument's strip and reveal its dense graduation pattern. [Text 1] > Add the 8-bit tag to the second strip and align the two endpoints to keep their schematic comparison clear. [Text 2]
Data: E16, NASA Landsat 8 mission page; graduation density is schematic.
Why here: Students see the reason to count distinct code choices in a sensor specification.
Talk: The numbers describe data collected by the sensors. | Delivered files can use a different container width. | We next count what a fixed number of binary places can represent.

## 50. `bit-combinations` topic 2, definition, 1.75 min (ends at 71.25)
**Bit depth is the number of bits available for a value.**
Text: L = 2ᵇ. L is the number of levels and b is the bit depth. / 2 bits give 2² = 4 levels.
Labels: Two binary places / Four codes
Remember: Bit depth tells how many levels are available, even when some levels are unused.
Screen: A two-slot code rack above four cards labelled 00, 01, 10 and 11, with an empty counting strip beneath.
Steps: Show each slot flipping between zero and one, then move the count of choices and slots into the power expression. [Text 1] > Fan out the four code cards below the two slots and move the 4 result under their shared bracket. [Text 2] > Attach code cards 00, 10 and 11 to the occupied leaf bins, leaving 01 visibly available. [Remember]
Data: Four codes derived for the running leaf demonstration.
Why here: The rack makes the exponent a count of places with two choices apiece.
Talk: Eight bits give 256 levels and twelve give 4096. | Available codes can exceed the number used in a particular image. | Topic 4 will use the input range too, to find the step.

## 51. `levels-change-grid-stays` topic 2, before_after, 1.5 min (ends at 72.75)
**Fewer levels can merge shades while keeping every address.**
Text: All 64 positions remain. / The 144 and 176 groups become one code shared by 19 positions.
Labels: Simulation / Eight-bit input / Two-bit output
Remember: Changing the number of levels can remove shade differences without changing the image dimensions.
Screen: Equal-size stacked 8 by 8 leaf views with both row guides aligned. Include one code key per view.
Steps: Show the original leaf above a placeholder grid with matching outline and every row and column aligned. > Copy each cell to the lower view at the same address and count positions along the matching edges. [Text 1] > Move the 144 and 176 shade chips into one bin and recolour their 19 lower cells together. [Text 2] [Remember]
Data: Synthetic leaf, uniform four-bin grouping from quantise-leaf; 9 cells at 144 and 10 at 176.
Why here: A paired view makes lost intensity detail distinguishable from losing points in space.
Talk: The two pictures have the same number of sites. | The change is in the set of values they can display. | The hole keeps its address here, whereas coarse sampling can miss that address.

## 52. `capture-limits` topic 2, limits, 1.25 min (ends at 74)
**A finer grid cannot undo blur before capture.**
Text: Separate features must still form separate patterns at the sensor.
Labels: Illustration / Lens image / Fine grid
Remember: Check both optical detail and sampling scale when judging what a camera can separate.
Screen: Two tiny marks through a schematic lens, ending as overlapping patches under a clear detector grid.
Steps: Show the two marks with a visible gap on the object side and follow their rays toward the lens. > Reveal overlapping patches on the sensor side, then draw a fine grid over the same merged light pattern. [Text 1] > Hold both object marks and their merged sensor pattern in view as the final line appears. [Remember]
Data: Illustration of optical blur and sensor sampling.
Why here: The diagram prevents using sample spacing as a complete promise of optical performance.
Talk: We have calculated an object distance per sample. | Lens blur and motion can also destroy detail. | More stored samples help when the arriving light still contains differences to record.

## 53. `representation-outline` topic 3, outline, 1 min (ends at 75)
**Ways to store colour**
Text: One picture can be stored as a decision, a shade or several colour readings at each position.
Screen: Roadmap on blue panel, with diagrams of a two-state tile, a grey tile, and three stacked panes on the current card; later cards at 40%.
Steps: Show the existing route with the third card highlighted. > Lift the three picture tiles from the current card and place each beneath the takeaway line. [Text 1]
Data: Illustration of image storage choices.
Why here: The outline says why several formats are worth learning for the same scene.
Talk: Start by asking what information the file must carry. | A decision can need less information than a photograph. | We will keep position fixed while changing what is stored there.

## 54. `why-two-values` topic 3, why, 1.25 min (ends at 76.25)
**Why learn binary images? Clean text can use two scan values.**
Text: A US National Archives guide allows 1-bit scans for clean, high-contrast print. / Faded or stained pages need 8-bit grey under that guide.
Labels: Schematic / Clean print / Faded print
Screen: Two schematic page swatches with a two-chip key beneath the clean page and a grey ramp beneath the faded one.
Steps: Show the clean page patch and slide its two chip values into the simple legend beside it. [Text 1] > Reveal the faded page patch and position the longer shade key beneath it without producing a simulated archival scan. [Text 2]
Data: E46, National Archives transfer guidance §3.2; schematic page patches.
Why here: The archival guidance gives a clear condition under which storing two states can be enough.
Talk: The wording is from a National Archives guide. | It conditions the choice on the source material. | Preserving faint marks is different from storing a good clean typeface.

## 55. `two-card-rules` topic 3, analogy, 1.25 min (ends at 77.5)
**Two card choices can miss a useful shade.**
Labels: Two choices / Many choices
Remember: A two-value representation can keep a decision; several shades can keep visible differences.
Screen: Three stadium seats each with a card holder. Three flags show black, mid-grey and white at the same time.
Steps: Show the three flags and hand each seated fan a card pack with only black and white on arrival. > Have the middle fan hold up one of the two available cards, and outline both it and the still-grey flag. > Hand the fan a second pack with a matching grey and allow all three flags to be matched. [Remember]
Data: Illustration using the stadium grid from the first topic.
Why here: Each flag is the desired value, the card pack is the range of codes and the chosen card is the stored value.
Talk: The fans are deliberately choosing shades. | A digital representation has a finite set of allowed values. | Sometimes two cards are exactly what a job needs.

## 56. `binary-mask` topic 3, definition, 1.5 min (ends at 79)
**A binary image stores one of two values at each position.**
Text: Use 1 for leaf and 0 for hole or bench in this drawn mask.
Labels: Illustration / 1 Leaf / 0 Other
Remember: Two allowed values store a class at each address and discard shades within that class.
Screen: Running leaf thumbnail beside a hand-drawn two-state mask, with leaf positions identified by the three brighter levels in its original.
Steps: Show the leaf outline with the hole and bench visible, and place a blank mask grid at the same scale. > Fill the hand-labelled leaf locations with ones while zero tags drop onto the bench and the hole. [Text 1] > Trace across three differently shaded original leaf locations to their shared mask value of one. [Remember]
Data: Synthetic leaf with a hand-labelled mask, constructed from the intended leaf region.
Why here: A mask shows why two values mean two classes in this example, even when the leaf has several shades.
Talk: A binary value can also mean yes or no in another task. | The choice of which value means foreground should be stated. | In analysis we will set an automatic rule and see which sites it misses.

## 57. `why-grey-display` topic 3, why, 1.25 min (ends at 80.25)
**Why learn grayscale images? Medical monitors need similar shades.**
Text: DICOM defines how a grayscale image should be presented on conforming displays. / The aim is perceptually similar shades within the display function’s limits.
Labels: Schematic / Same image / Display A / Display B
Screen: One greyscale strip at centre feeds two monitor outlines, with a shared presentation instructions card above.
Steps: Attach the same image strip to the two monitor connections and open the DICOM presentation instructions card. [Text 1] > Send copies of its instructions to both displays and reveal paired shade steps within a common bracket. [Text 2]
Data: E19, passage in DICOM Supplement 33; schematic standard, no device test.
Why here: Having numbers in a file and displaying them consistently are two tasks students may otherwise conflate.
Talk: This is a specification, with no measured test result shown. | Matching stored numbers alone does not specify how a screen presents them. | Focus now on what the stored shade numbers mean.

## 58. `one-grey-number` topic 3, definition, 1.5 min (ends at 81.75)
**A grayscale image stores one shade value per pixel.**
Text: At 8 bits the codes here run from 0 to 255. / The codes 144 and 208 give two lighter leaf shades.
Labels: Simulation / Grey scale / One value
Remember: Grayscale stores a light-to-dark value at each position with no colour components.
Screen: Leaf grid and 0–255 shade bar with 144 and 208 marked, with two enlarged leaf cells above their ruler positions.
Steps: Set both grey endpoints and slide a single number chip from one empty cell toward the scale. [Text 1] > Lift the 144 and 208 cell chips from the leaf and connect them to their two positions on the bar. [Text 2] > Return a single chip to each addressed cell and remove the magnifier without changing the shades. [Remember]
Data: Synthetic leaf, r3c3 = 144 and r3c5 = 208.
Why here: Two sample codes make a one-value representation concrete and prepare the three-value version.
Talk: One value can have more than two available levels. | We are using a teaching display where larger codes look lighter. | Colour adds a different kind of distinction at the same position.

## 59. `why-rgb-assignment` topic 3, why, 1.5 min (ends at 83.25)
**Why learn RGB? NASA used three filtered views of Mars.**
Text: NASA mapped images at 751, 527 and 445 nm to red, green and blue. / The false-colour view made subtle material differences more apparent.
Labels: Schematic / 751 nm / 527 nm / 445 nm
Screen: Three monochrome input strips lead to red, green and blue output components and one schematic composite.
Steps: Line up the three filtered input strips and transfer their wavelength tags to the corresponding red, green and blue connectors. [Text 1] > Slide the three assigned layers together and outline the composite as a false-colour view. [Text 2]
Data: E39, NASA Curiosity Mastcam false-colour example; scheme of band assignment.
Why here: Students see RGB as a combination rule that can display information other than natural colour.
Talk: The bands are assigned in the order written. | This composite highlights material differences without directly measuring composition. | We can learn the display rule using three stage lamps.

## 60. `three-stage-lamps` topic 3, analogy, 1.5 min (ends at 84.75)
**Three lamps can shine on the same spot.**
Labels: Red lamp / Green lamp / Blue lamp
Remember: Three component values can act together to display one colour at one position.
Screen: A small stage with three separately labelled lamps and one common spot on a neutral backdrop.
Steps: Begin with the spot dark and three lamp beams outlined with distinct line styles before they are switched on. > Raise the red lamp, then the green lamp to an equal level, following both beams to the same yellow-lit spot. > Raise the blue lamp to the same level and leave the three input dials visible beside the pale spot. [Remember]
Data: Illustration of additive colour mixing.
Why here: The lamps are output components, their settings are numbers and the common spot is one addressed image element.
Talk: Lights add at the spot. | Paint mixtures follow a different process. | Here we use equal display settings for the example and avoid claiming all lamps have equal physical output.

## 61. `rgb-triplet` topic 3, definition, 1.5 min (ends at 86.25)
**RGB represents colour with red, green and blue values.**
Text: Here (R, G, B) = (255, 0, 0) displays red. / (255, 255, 0) displays yellow.
Labels: R Red / G Green / B Blue
Remember: RGB stores three ordered numbers per position, one for each display primary.
Screen: Three 0–255 value columns, their named lamp icons, a tuple strip and a single preview square.
Steps: Slide 255 into the red slot and zeros into green and blue, then route those levels to the preview square. [Text 1] > Lift green to 255 and move that new value into the middle slot before turning the preview yellow. [Text 2] > Keep blue at zero and trace the first two source values to the one preview square. [Remember]
Data: Synthetic example in a standard RGB display scale.
Why here: The order makes the tuple interpretable and clarifies that values share an address.
Talk: A triplet's order needs a convention. | Each component uses the same code range in this example. | Next separate one component across many positions.

## 62. `why-separated-colour` topic 3, why, 1.25 min (ends at 87.5)
**Why learn colour channels? Green carried the strongest pulse trace.**
Text: In a 2008 study, researchers measured heart rate from skin video taken more than 1 m away. / Green carried the strongest pulse signal. Red and blue also carried it.
Labels: Schematic / Skin video / Red / Green / Blue
Screen: A camera and skin patch above three equal-length output strips, with a qualitative strongest marker for green.
Steps: Draw a distance bracket with the reported greater-than-1-m label between camera and skin patch. [Text 1] > Split the video icon into three labelled strips and move the strongest marker onto green, leaving the others visible. [Text 2]
Data: E20, Verkruysse and colleagues, abstract; no invented pulse waveform.
Why here: This gives a reason to keep components separate when the signal of interest is uneven across them.
Talk: They used a consumer camera in ambient light. | Strongest describes the pulse signal in this experiment. | The result does not assign amplitudes to individual patients here.

## 63. `colour-planes` topic 3, definition, 1.75 min (ends at 89.25)
**A colour channel holds one component across the image.**
Text: The red channel collects the R value from every RGB triplet. / Green and blue form matching grids.
Labels: R Red / G Green / B Blue / Same address
Remember: Channel grids share the same addresses so their values can be recombined into colours.
Screen: Three aligned 2 by 2 planes and two coloured cells from a small sample picture, with small removable value tabs.
Steps: Lift the red tabs from the sample triplets and insert each into the red plane at the original cell address. [Text 1] > Slide the green and blue tabs into their corresponding planes, fixing all grids to the same row and column origin. [Text 2] > Run one address guide through all three planes and bring the aligned triplet back into view. [Remember]
Data: Synthetic small RGB example, with red and yellow next to each other.
Why here: Separating and rejoining one address shows how component arrays carry the colour image together.
Talk: A plane is still a two-dimensional array. | A Bayer mosaic measures one colour per photosite. | The other two values at each location are estimated from nearby readings by interpolation.

## 64. `why-matrix-order` topic 3, why, 1.25 min (ends at 90.5)
**Why learn image matrices? Wrong orientation data can flip an MRI.**
Text: Researchers reported left-right flips in public MRI databases in 2020. / Wrong or missing orientation information left paired volumes inconsistent.
Labels: Schematic / Volume A / Volume B
Screen: Two asymmetric schematic slices with one mark each, and header tabs showing how array columns map to left and right.
Steps: Place the paired slices side by side with their opposite orientation arrows and highlight the differing marked sides. [Text 1] > Lift the header tags above each slice and link the inconsistency to their direction mapping without selecting a correct volume. [Text 2]
Data: E47, abstract and results; schematic pair, no patient image.
Why here: The case makes the address convention consequential when data move between systems.
Talk: The report identified systematic errors and the databases were corrected. | The method exposes a discrepancy between volumes of a person. | For the depicted pair, which one is wrong stays unknown.

## 65. `leaf-matrix` topic 3, definition, 1.5 min (ends at 92)
**An image matrix stores values in row and column order.**
Text: A(r,c) means the value at row r and column c. / A(4,4) = 16 and A(4,5) = 208.
Labels: Simulation / Row r / Column c
Remember: Read the row and column convention before interpreting where a matrix value belongs in space.
Screen: Running leaf beside an 8 by 8 set of empty aligned cells, with row and column indices starting at one.
Steps: Slide numeric tags over the corresponding squares of the leaf and copy the grid into the empty table. [Text 1] > Trace the fourth row across, touch its fourth and fifth positions and lift their values into the two expressions. [Text 2] > Return both results to their positions and keep the direction arrows next to the table. [Remember]
Data: Synthetic running 8 by 8 leaf, with original values unchanged.
Why here: Pointing to adjacent addresses makes indexing reproducible before the crop uses those same coordinates.
Talk: Our convention starts indexing at one. | Software can start at zero. | Direction metadata can matter even when shape and values stay the same.

## 66. `why-colour-coordinates` topic 3, why, 1.5 min (ends at 93.5)
**Why learn HSV? A tomato camera still needed enough light.**
Text: In a 2024 four-tomato experiment, the algorithm marked about half the real area around 1,600 lux. / It used HSV colour segmentation.
Labels: Schematic / About 1,600 lux / Marked area
Screen: A tomato outline beside an area strip from none to full and a separate illumination label.
Steps: Show the outline with the illumination label, then fill about half the separate area strip without painting a measured location onto the tomato. [Text 1] > Attach the HSV method label to the strip and hold the outline at its original size. [Text 2]
Data: E28, four ripe tomatoes in one controlled machine vision setup; schematic area summary.
Why here: The example motivates a colour coordinate choice while preventing promises of immunity to lighting.
Talk: Lux measures illumination. | The area result applies to this setup and these tomatoes. | We next give colour a direction on a wheel so students can interpret the coordinate.

## 67. `compass-of-colours` topic 3, analogy, 1.25 min (ends at 94.75)
**A colour dial gives each colour family a direction.**
Labels: Direction / Strength / Light level
Remember: A colour can be described by its family, strength and light level.
Screen: A paint display with a round rainbow dial, a centre-to-rim track and a separate vertical light dimmer.
Steps: Show a pin on the red direction and put the dimmer halfway up while the radial track remains clear. > Turn the pin toward green, then stop its direction and slide it closer to the middle to wash the green out. > Move the dimmer down and darken the selected swatch while keeping the two dial positions steady. [Remember]
Data: Illustration of three independent display controls.
Why here: Direction maps to hue, radial travel to saturation and the dimmer to value.
Talk: The dial describes colour coordinates rather than the pigments in a paint recipe. | A hue direction starts again after a full turn. | The middle of the disk is grey, so its direction ceases to tell us much.

## 68. `hue-angle` topic 3, definition, 1.5 min (ends at 96.25)
**Hue is the angle of the colour family on a wheel.**
Text: Red is 0°, green 120° and blue 240°. / 360° returns to 0°.
Labels: Hue angle (degrees)
Remember: Hue wraps around, so colours just below 360° can resemble colours just above 0°.
Screen: Colour wheel with marked angular ticks, distinct letters for the primaries and an arrow from the centre.
Steps: Start the arrow at red and sweep one third of a turn to green, then another third to blue. [Text 1] > Complete the circle to the same red direction and put the 360° tag above the 0° tick. [Text 2] > Hold both endpoint labels at the same direction and highlight the joined ends of the scale. [Remember]
Data: Conventional HSV primary angles.
Why here: The wrap becomes visible early enough to explain why red may span both ends of a numeric range.
Talk: Hue is an angle from 0 to 360 degrees with the endpoints identified. | A grey pixel has no meaningful colour direction. | Angle is one coordinate of the next representation.

## 69. `hsv-coordinates` topic 3, definition, 1.75 min (ends at 98)
**HSV describes colour by hue, saturation and value.**
Text: H is colour angle, S is colour strength, and V is the highest RGB component on a 0–100% scale. / RGB (255, 0, 0) gives HSV (0°, 100%, 100%).
Labels: Hue wheel / Saturation radius / Value scale
Remember: Changing from RGB to HSV can make colour selection easier while using the same underlying image.
Screen: The wheel, radius and value bar face the three lamp controls. Both representations point toward the same red swatch.
Steps: Show the lamp triplet beside an empty angle tag, radial slider and vertical value bar, then put each definition on its control. [Text 1] > Copy red's angle to zero, move the radial marker to full strength and lift the value bar to full scale. [Text 2] > Connect both coordinate sets to the same swatch while the RGB and HSV labels stay attached to their own controls. [Remember]
Data: Synthetic pure red, using standard HSV coordinates on a 0–100% scale for S and V.
Why here: Matched output teaches that RGB and HSV are different coordinate systems for the same colour.
Talk: Saturation describes separation from grey. | For this pure red the red component is at full scale and the others are zero. | HSV value is a defined coordinate rather than a direct physical light measurement.

## 70. `choose-picture-representation` topic 3, goal, 1.5 min (ends at 99.5)
**The job determines how much each picture position must store.**
Text: Use a two-value map for a kept region, grey for shade detail and RGB when colour matters.
Labels: Mask / Grey / Colour
Remember: Choose a representation that preserves the differences the decision depends on.
Screen: Three frames of the same leaf silhouette. First is the hand mask, second the running leaf, third an explicitly illustrated colour rendering.
Steps: Show the equal frames on one vertical alignment so all versions keep the same address geometry. > Move a decision tick, grey ramp and colour wheel below their matching frames and attach the job descriptions. [Text 1] > Circle the same site across all three and put its one or three stored components beneath it. [Remember]
Data: Synthetic leaf mask and grayscale leaf; illustrated possible colour display.
Why here: The side-by-side addresses make storage choices depend on the information the application needs.
Talk: A saved mask can be enough for counting area after segmentation. | Shade distinctions remain in the middle frame. | A colour version would need colour data at capture, which the teaching leaf does not have.

## 71. `grey-colour-limit` topic 3, limits, 1.25 min (ends at 100.75)
**Colour becomes hard to judge near grey.**
Text: When saturation approaches zero, hue gives less useful evidence about the scene.
Labels: Hue direction / Saturation
Remember: A hue value is weak evidence when a pixel is nearly grey.
Screen: A pair of saturation tracks on a shared wheel, carrying one red and one green swatch from rim to centre at matching value.
Steps: Set the two markers near the outer rim and connect them to visibly different swatches beside the wheel. > Slide both inward along their original angles and fade their swatches toward the same grey. [Text 1] > Keep the separate angles visible at the grey centre and bracket the matching output swatches. [Remember]
Data: Illustration of HSV at matched value; no study results.
Why here: The limit prevents students from trusting a hue number when little colour is available to support it.
Talk: The angles stay labelled while the displayed colours converge. | At exactly zero saturation a hue convention may still assign a number. | Check useful colour strength and lighting when making a colour decision.

## 72. `quality-outline` topic 4, outline, 1 min (ends at 101.75)
**Image quality**
Text: Match detail to the task. Keep meaningful shade differences. Count the storage cost of the choice.
Screen: Six cards on the blue route panel. Show the quality card with a detail bracket, shade ruler and file block. Future two cards at 40%.
Steps: Show the route with the first four cards at full opacity, then lift the bracket, ruler and file from the fourth card. [Text 1]
Data: Illustration of the three quality choices.
Why here: The outline shifts the lecture from how a camera works to whether the results suit a job.
Talk: We already have a way to calculate object distance per pixel. | Now identify the smallest feature the job needs. | Space and intensity do not have the same limits.

## 73. `why-feature-scale` topic 4, why, 1.25 min (ends at 103)
**Why learn spatial resolution? Small buildings can disappear.**
Text: USGS explains that a 30 m pixel represents a 30 × 30 m ground square. / At this scale a football field can be seen, while small buildings cannot.
Labels: Schematic / 30 m cell / Football field / Small building
Screen: A 30 m grid drawn over schematic outlines of a field and small building, with no invented building dimensions.
Steps: Place the labelled 30 m square on the ground diagram and repeat it across the two schematic outlines. [Text 1] > Trace the visible sequence of cells across the field and outline the building location separately beneath the grid. [Text 2]
Data: E5, USGS image selection guide, page 3; schematic feature outlines.
Why here: A map scale has a practical purpose only when it is compared with the feature size.
Talk: The source is comparing features at one ground sampling scale. | No fixed building dimensions are given here. | For the leaf we can count the exact number of samples across the target.

## 74. `choose-scale-for-hole` topic 4, apply, 1.75 min (ends at 104.75)
**Choose enough samples across the feature the job needs.**
Text: Across a 16 mm view, 8 columns give 2 mm/pixel. / The simulated 2 mm hole spans 2 ÷ 2 = 1 pixel. With 16 columns it spans 2 pixels.
Labels: Simulation / View width / Hole width
Remember: Work from the smallest feature you must find and the width of the scene.
Screen: A fixed 16 mm ruler and schematic 2 mm hole width, with stacked eight- and sixteen-column outlines. Draw the second as a proposed capture grid.
Steps: Mark the 16 mm view on the upper grid and move width and column count into its 16 ÷ 8 calculation. [Text 1] > Fit the hole bracket to one upper cell, then double the proposed lower column count while keeping the field width fixed. > Move the two hole-width and scale values into their quotients and mark one upper and two lower cells. [Text 2] [Remember]
Data: Synthetic leaf with a modelled 2 mm hole and hypothetical finer acquisition across the same view.
Why here: Students make a task choice by counting positions across a target instead of comparing image dimensions in isolation.
Talk: The hole is one cell wide in the running image. | The lower grid is a planning estimate for a new capture. | Alignment and blur matter, so test the choice on actual features.

## 75. `why-small-shade-step` topic 4, why, 1.5 min (ends at 106.25)
**Why learn intensity resolution? A narrower display revealed strokes.**
Text: In a 30-person study, two readers found 57% of acute strokes with standard CT display and 71% with an adjustable narrow range. / The same recorded data were displayed differently.
Labels: Schematic / Standard display / Narrow range / Detection sensitivity
Screen: Two vertical bars on a shared 0–100% vertical axis, with one neutral CT stack icon above both to indicate the data source.
Steps: Keep one schematic CT stack above the empty comparative axis and align the two display labels at the baseline. > Raise the two bars to 57% and 71% and reveal the figures at their tops. [Text 1] > Connect both bars to the same fixed stack and keep the different display settings indicated below. [Text 2]
Data: E50, 1999 study abstract; results for two readers and 30 people, with 21 patients and 9 controls.
Why here: The example shows that mapping a narrower useful range can make smaller differences visible on a display.
Talk: Sensitivity refers to finding acute strokes in this study. | The acquisition did not change. | We use an ideal uniform coding example next to calculate the step between bins.

## 76. `visible-code-step` topic 4, definition, 1.75 min (ends at 108)
**Intensity resolution describes the smallest level step we can encode.**
Text: Step Δ = R ÷ 2ᵇ. R is the input range width and b is bit depth. / With R = 256 and b = 2, Δ = 64.
Labels: Uniform bins / Input code
Remember: A smaller uniform step can preserve finer intensity differences when the input span stays fixed.
Screen: A 0–256 shade ruler with a short 144-to-176 bracket inside the [128,192) bin.
Steps: Lay a range bracket from 0 to 256 and show four equal slots as the two-bit label attaches to the ruler. > Lift the range width and bit count into their equation positions, naming each in place. [Text 1] > Return 64 to one bin span and slide 144 and 176 together into that bin. [Text 2] [Remember]
Data: Synthetic uniform [0,256) coding convention for the leaf.
Why here: One formula connects the number of choices to the span each choice covers.
Talk: Note that 256 is the excluded top of the input interval. | For 8 bits the step is 1 on the same input scale. | A difference smaller than one step can still straddle a boundary.

## 77. `why-large-blocks` topic 4, why, 1.25 min (ends at 109.25)
**Why learn pixelation? Blocks did not reliably hide identity.**
Text: In a 2016 study, a network identified the correct person in 57% of mosaiced photos among 530 known celebrities. / The test used 16 × 16 windows.
Labels: Schematic / Mosaiced input / Study result
Screen: An anonymous face-shaped tile silhouette at left and a result card beside it. Use no actual face or identity sequence.
Steps: Show the tiled silhouette as a schematic input and move the 57% study card into the space beside it. [Text 1] > Bracket one block and attach the reported 16 × 16 window size to the input depiction. [Text 2]
Data: E44, FaceScrub study reported in the introduction; tiled face is schematic.
Why here: The observed result shows a practical limit of relying on large visible blocks to hide all usable cues.
Talk: The choices were limited to 530 known people. | The number applies to that test condition. | We now isolate how blockiness arises without changing the shade scale.

## 78. `large-visible-tiles` topic 4, definition, 1.5 min (ends at 110.75)
**Pixelation is visible blockiness when few pixels are shown large.**
Text: Here one sample square is drawn as a 2 × 2 block on screen. Its shade is unchanged.
Labels: Simulation / Source sample / Same shade
Remember: Making the same stored pixels larger can reveal their square boundaries without adding detail.
Screen: Odd-site 4 by 4 leaf on top, with an enlarged 8 by 8 display under it, each source square outlined.
Steps: Show the compact grid and transfer one source square into the magnifier at the matching position below. > Repeat that square across two rows and two columns, keeping the fill identical and the outline crisp. [Text 1] > Apply the same repetition to the full image and hold the borders that reveal its sixteen source squares. [Remember]
Data: Synthetic odd-site leaf shown twice as wide and high by repetition.
Why here: The same shades and coarser source grid isolate blockiness from differences in how values are coded.
Talk: The larger display has no new detail. | Colour depth did not change in this example. | More points at acquisition would be a different action.

## 79. `why-detector-specks` topic 4, why, 1.25 min (ends at 112)
**Why learn image noise? Curiosity recorded streaks and specks.**
Text: On 20 May 2024 solar particles struck Curiosity’s navigation-camera detector, producing streaks and specks. / NASA also notes that processing can make grain more visible.
Labels: Schematic / Detector event / Separate processing effect
Screen: A Mars scene contour above a detector pane and a separately labelled box illustrating grain from processing.
Steps: Keep the schematic Mars background still and move a few particle symbols toward the detector pane. > Reveal streak and speck symbols on that pane and keep the background outlines fixed. [Text 1] > Draw attention to the separate grain inset while retaining its own label and leaving the detector event unchanged. [Text 2]
Data: E12, NASA photojournal page; schematic artifacts, no reenacted video.
Why here: Separating two visible effects prevents misreading all texture in the imagery as ground detail.
Talk: The rover navigation camera was looking at a mostly unchanged scene. | Particle strikes made streaks and specks. | The grain mentioned by NASA is a separate processing-related effect.

## 80. `speckled-glass` topic 4, analogy, 1.25 min (ends at 113.25)
**A marked window can put specks over a steady view.**
Labels: Steady view / Marks on glass
Remember: Visible changes in a picture can come from the measurement rather than the scene.
Screen: A drawn landscape behind a clear sliding pane with a few opaque specks well separated from the landscape lines.
Steps: Show the bare view first and leave the marked pane parked off the edge of the viewing area. > Slide the pane in front of the view and track a speck across a stationary corner of the landscape. > Stop the pane with its speck still on the view and trace the landscape edge beneath it. [Remember]
Data: Illustration of a disturbance added to the view.
Why here: Landscape is wanted scene detail, the pane is the observation path and the moving specks are unwanted changes.
Talk: A sensor can produce varying readouts even with no dirty glass. | Here moving the pane makes the origin visible. | A single recorded picture may mix the two without showing what caused each mark.

## 81. `unwanted-image-variation` topic 4, definition, 1.5 min (ends at 114.75)
**Image noise is unwanted variation in recorded picture values.**
Text: Example: a steady value of 16 is recorded as 20. / Additive example: 16 + 4 = 20.
Labels: Simulated change / Intended value / Recorded value
Remember: Check whether changes come from the scene or from the sensor and processing chain.
Screen: Zoom to one bench cell from the leaf and show small aligned level rulers for intended and recorded values.
Steps: Mark the original leaf bench cell at 16 and copy its level marker to the first ruler without changing the background. > Add a 4-unit arrow to the lower ruler and move its recorded marker to 20. [Text 1] > Lift both segments into the addition, then point the 20 result back to the changed cell. [Text 2] [Remember]
Data: Synthetic temporary version of a bench cell in the running leaf, +4 code units.
Why here: A one-cell change defines noise without relying on any later statistics vocabulary.
Talk: A detector can add or subtract from what we hoped to measure. | This is an additive toy example, not a universal noise model. | Weak differences are harder to interpret when the readings also vary.

## 82. `why-separate-shades` topic 4, why, 1.25 min (ends at 116)
**Why learn contrast? Processing made Mars tracks easier to see.**
Text: NASA processed a Curiosity image for contrast, sharpness and lens distortion. / The processed view made textures and wheel tracks clearer.
Labels: Schematic / Dust-muted view / Processed view
Screen: Two schematic ground cutouts with matching outlines below one shared rover icon; attach three edit tags to the second.
Steps: Set the 7 November 2024 image date above both panels and draw all three processing tags toward the second panel. [Text 1] > Reveal wheel-track outlines in the schematic processed panel and leave all three edit tags attached together. [Text 2]
Data: E41, MARDI image description; schematic comparison of reported visibility.
Why here: The case makes separability visible while keeping a combined processing result tied to all its steps.
Talk: The dusty lens muted details in the source image. | NASA describes several processing steps together. | The contrast calculation next is a separate simulation in which we can change just one thing.

## 83. `marked-rubber-band` topic 4, analogy, 1.5 min (ends at 117.5)
**Stretching a rubber band moves its marks farther apart.**
Labels: Fixed middle / Marks / End stops
Remember: Increasing contrast can spread levels apart until the storage limits stop them.
Screen: A rubber band with four numbered marks on a tabletop ruler, anchored at a middle mark with visible end stops.
Steps: Show the band resting slack but straight, with its small colour marks crowded around the anchored middle position. > Pull both ends outward equally and follow two neighbouring marks as the distance between them grows. > Stop a mark at the edge of the ruler while a different mark can still move, then hold the final spacings. [Remember]
Data: Illustration of expanding differences about a reference.
Why here: Marks are code values, the anchor is the chosen centre, stretching is gain and the end stops are code limits.
Talk: Rubber can stretch unevenly. | Our arithmetic uses the same multiplier for every distance before clipping. | The stops stand for the range of numbers the image can store.

## 84. `contrast-around-centre` topic 4, definition, 2 min (ends at 119.5)
**Contrast is the difference between image levels.**
Text: Multiply distances from centre c by gain g, then add c. / With c = 128 and g = 2, 144 becomes 128 + 2 × (144 − 128) = 160. / Clip results to 0–255.
Labels: Simulation / Centre c / Gain g
Remember: Gain spreads levels around a centre. Extreme results clip at the stored limits.
Screen: Paired 0–255 rulers with a fixed 128 pin and highlighted 144 and 176 marks on the upper ruler.
Steps: Anchor both rulers at 128 and show the two same-side distances to the fixed centre. [Text 1] > Lift centre, gain and first input into the formula, then move the first mark from 144 to 160 below. [Text 2] > Move the second to 224, carry 208 toward 288 and cap it at 255. [Text 3] [Remember]
Data: Synthetic running leaf; gain 2 around code 128 with clipping.
Why here: The pivot clarifies how multiplication of differences changes contrast instead of merely adding a constant.
Talk: The pair starts 32 units apart and ends 64 apart before any clipping of that pair. | Below the centre a positive gain greater than one lowers the output. | Values outside the stored range stop at the nearest endpoint.

## 85. `leaf-contrast-comparison` topic 4, before_after, 1.5 min (ends at 121)
**Gain doubles the gap between two unclipped leaf levels.**
Text: The codes 144 and 176 begin 32 apart. / After gain 2 about 128 they become 160 and 224, which are 64 apart.
Labels: Simulation / Original / Gain 2
Remember: Gain multiplies differences between levels that stay within the allowed range.
Screen: Two identical-size leaf grids beside aligned 0–255 shade rulers. Outline one 144 cell and a neighbouring 176 cell in both grids.
Steps: Show the two copies and stretch a bracket from 144 to 176 on the original ruler, returning it to the corresponding original cells. [Text 1] > Apply the gain around fixed 128, move the two markers to 160 and 224, then drop the 64 bracket beside their corresponding output shades. [Text 2] > Show 16 and 208 clipping separately at 0 and 255 while the middle bracket stays labelled. [Remember]
Data: Synthetic leaf with gain 2 around 128 and clipping to 0–255.
Why here: The same image seen before and after makes the arithmetic a visible change of separability, while showing which codes clip.
Talk: There are four distinct source levels. | Here the middle pair doubles its difference because neither endpoint of that pair clips. | 16 and 208 do clip, so the same rule need not apply to all pairs.

## 86. `why-image-lightness` topic 4, why, 1.25 min (ends at 122.25)
**Why learn brightness? Crash results differed on unlit roads.**
Text: IIHS found a 27% lower pedestrian crash rate overall for equipped vehicles. / On unlit roads at night it found no difference in crash risk.
Labels: Schematic / All conditions / Unlit roads at night
Screen: A neutral road icon with two condition cards below it and no individual pedestrian or vehicle trace.
Steps: Open the overall card and bracket the reported difference between equipped and unequipped vehicles. [Text 1] > Reveal the unlit-roads card beside it and align the two risk markers without assigning a numeric rate. [Text 2]
Data: E13, IIHS US police-reported crash analysis, 2022; schematic comparisons.
Why here: Lighting is a reason to ask whether useful levels reach the image, without treating a crash analysis as a camera test.
Talk: The link to image brightness is our teaching link. | The analysis does not establish camera brightness as the cause. | Real illumination and adding an offset to a stored image are distinct actions.

## 87. `sliding-tone-cards` topic 4, analogy, 1.25 min (ends at 123.5)
**Nudging a card rack shifts all its cards together.**
Labels: Move together / End stop
Remember: Adding the same amount moves levels together until they reach a limit.
Screen: A horizontal slot rack with three shade cards and a mechanical stop on the far right.
Steps: Show three cards clipped into the rack at uneven spacing and draw the same-length guide arrow from each card. > Push the rack right until the first card reaches the end stop, keeping other distances unchanged on the way. > Let the other cards follow their guide arrows while the stopped card stays at the endpoint. [Remember]
Data: Illustration of common offset with an upper limit.
Why here: Rack travel is the common brightness offset, card positions are codes and the stop is the greatest allowed code.
Talk: The rack is an aid for looking at equal shifts. | In the calculation each result can clip independently. | The offset alone does not create differences between the codes that do not clip.

## 88. `brightness-offset` topic 4, definition, 1.75 min (ends at 125.25)
**Brightness adjustment adds the same amount to each image value.**
Text: y = x + a. x is the input, a the added amount and y the result before clipping. / 176 + 64 = 240. Clip results to 0–255.
Labels: Simulation / Input / Adjusted
Remember: Unclipped levels keep the same separation after a brightness offset.
Screen: Two leaf panels with a common 0–255 ruler. Mark 176 and 208 before the operation and leave output tags blank.
Steps: Place identical copies of the leaf above and below the ruler, marking the starting values of two squares. > Carry 176 and the common +64 arrow into the formula and return the 240 tag to its output cell. [Text 1] [Text 2] > Push the 208 group past the top of the range on the ruler, then hold its recorded results at 255. [Remember]
Data: Synthetic leaf; +64 shifts levels 16, 144, 176, 208 to 80, 208, 240, 255 respectively.
Why here: The moving ruler and matching image let students distinguish a common shift from a spread change.
Talk: The four original 208 sites clip. | With a negative offset some values can clip at zero. | Compare the separation of uncut marks before and after the adjustment.

## 89. `leaf-offset-comparison` topic 4, before_after, 1.5 min (ends at 126.75)
**An equal shift keeps gaps until a shade clips.**
Text: 144 and 176 move to 208 and 240, still 32 apart. / 208 would reach 272, so the output stops at 255.
Labels: Simulation / Original / Offset +64
Remember: Brightness offsets preserve unclipped gaps, while clipping can change them.
Screen: Aligned 0–255 shade rulers and two equal leaf views. Include a short beyond-scale extension on the calculation ruler only.
Steps: Place 144 and 176 on the first ruler and transfer them with matching 64-unit arrows to their new positions. [Text 1] > Guide the 208 marker to 272 on the calculation extension, then return it to the actual output boundary. [Text 2] > Fill the adjusted cells in the second view, highlighting the four capped cells separately from the unclipped pair. [Remember]
Data: Synthetic running leaf, +64 with clipping to 0–255.
Why here: The visible equal shifts contrast with the changed spacing in the gain example and show how clipping creates an exception.
Talk: The dark bench rises from 16 to 80. | Both middle codes shift by 64, so their gap stays unchanged. | The brightest four cells reach the endpoint and lose information about the excess.

## 90. `why-file-volume` topic 4, why, 1.25 min (ends at 128)
**Why learn image storage? A satellite can send fewer values.**
Text: NASA describes reducing EPIC image file size by factors of 4, 16 or 64 when 2 × 2, 4 × 4 or 8 × 8 grids become single values.
Labels: Schematic / Grouped sites / One output
Screen: Three schematic source blocks at left with dimensions on their edges, each connected to one square at right.
Steps: Bring the three labelled blocks onto the same left edge and keep one output square waiting opposite each. > Close the blocks into their corresponding single output squares and attach the reported reduction factors beside the respective arrows. [Text 1]
Data: E24, archived EPIC description; schematic of the documented regrouping.
Why here: The transmission trade-off gives students a physical reason to calculate the file payload.
Talk: The description covers averaging or decimating. | EPIC mostly uses 2 by 2 averaging. | The next calculation holds the per-pixel code width constant so only the grid size changes.

## 91. `crate-of-packets` topic 4, analogy, 1.25 min (ends at 129.25)
**Twice as many rows and columns need four times the slots.**
Labels: Before / Double rows / Double columns
Remember: Doubling both image dimensions quadruples the number of positions to store.
Screen: A shallow crate tray with two rows and two columns of identical packets. Three matching empty trays wait beside it.
Steps: Show the full original tray with every packet identical in size and label the two directions as it faces the audience. > Stack an identical tray below to double the rows, and then copy both trays side by side to double the columns. > Outline all four original-size areas as the complete larger arrangement rests on the table. [Remember]
Data: Illustration of a grid count and fixed packet size.
Why here: Each slot is a pixel, packets represent its stored values and tray area counts how many positions need storage.
Talk: Real files contain headers and can use compression. | The packets here all cost the same. | For a colour image each slot holds more than one packet.

## 92. `raw-image-size` topic 4, definition, 2 min (ends at 131.25)
**Uncompressed size grows with positions, channels and bits.**
Text: S = W × H × C × b. S is bits, W width, H height, C channels, b bits per channel. / Leaf: 8 × 8 × 1 × 8 = 512 bits. 512 ÷ 8 = 64 bytes.
Labels: Simulation
Remember: With channels and bit depth fixed, doubling both dimensions quadruples raw storage.
Screen: The leaf grid with width and height brackets, a one-channel card and an eight-bit packet beside an empty calculation strip.
Steps: Lift the edge counts, channel count and packet width from their own locations into four empty multiplication slots. [Text 1] > Unroll the 512-bit payload and group bits in eights along the strip, then land the 64-byte tag. [Text 2] > Place a double-width, double-height outline underneath and mark four original-size quadrants with their equal payloads. [Remember]
Data: Synthetic single-channel 8 by 8 leaf. Calculation excludes headers and compression.
Why here: The moving factors keep channels and per-channel bit depth separate from spatial dimensions.
Talk: For the same dimensions and bit depth a three-channel image has triple the raw payload. | Doubling width and height would give 256 bytes for the one-channel payload. | An actual file can include headers or compression.

## 93. `detail-capture-limit` topic 4, limits, 1.25 min (ends at 132.5)
**A larger display cannot bring back a missed feature.**
Text: Odd-row and odd-column sampling misses the hole’s address. / Enlarging those samples repeats the values that survived.
Labels: Simulation / Original hole / Coarse display
Remember: Test the capture scale against the feature before trusting a larger-looking image.
Screen: Aligned original leaf and enlarged odd-site version. The original row 4 and column 4 meet where the coarser display has no source sample.
Steps: Show the original leaf and cross its fourth row and column in a separate thin overlay. > Move the odd-site sample dots to the right grid and reveal that none occupies the original hole address. [Text 1] > Grow the right grid to the same display width and keep every source-to-output mapping visible. [Text 2] [Remember]
Data: Synthetic leaf and its odd-site selection.
Why here: The hole links the topic’s chosen scale and enlarged display to an identifiable lost address.
Talk: With a different grid origin the hole might have been sampled. | Enlarging adds no new detail. | If a feature matters, improve acquisition or verify that the existing data can support the job.

## 94. `analysis-outline` topic 5, outline, 1 min (ends at 133.5)
**Reading image values**
Text: Count shades to see what an image contains. Change values or keep a region to suit the next task.
Screen: Six-card blue panel with the fifth card expanded into four shade stacks and a rectangle over a leaf. Last card at 40%.
Steps: Keep the first five cards at full opacity and lift the little groups of squares out of the fifth card. > Place the crop rectangle over the leaf icon next to the groups as the takeaway comes in. [Text 1]
Data: Illustration of image-analysis choices.
Why here: The outline shows the distinction between describing a picture and changing the input to a later decision.
Talk: Counting shades can reveal things that are hard to see by eye. | A crop changes what is included. | We will keep following the same leaf.

## 95. `why-typical-levels` topic 5, why, 1.5 min (ends at 135)
**Why learn intensity distributions? Typical CT levels helped a model.**
Text: In a 2023 study, giving a model typical lesion intensities raised average precision for detecting kidney tumours from 64.6% to 75.5%.
Labels: Schematic / Average precision / Baseline / With intensity guidance
Screen: Two horizontal bars with 0–100% common scale and a small guidance card above the second bar.
Steps: Show both empty bar tracks with the average-precision scale shared underneath and the CT indicator fixed above. > Move the guidance card toward the second track and extend both bars to their reported values. [Text 1]
Data: E42, study abstract, reported average-precision result for kidney tumours.
Why here: An intensity pattern can contain information relevant to a model even when it is too simple to say where a lesion is.
Talk: Average precision is the study metric. | The two numbers are not the percentages of tumours found. | We can count which levels are common in our teaching leaf without a model.

## 96. `sort-grey-tiles` topic 5, analogy, 1.5 min (ends at 136.5)
**Sorting tiles by shade shows which shade is common.**
Labels: Same shade / Number of tiles
Remember: Counting tiles by shade tells how common each value is while dropping its location.
Screen: A small loose set of tiles from a preview of the leaf crop at left and four empty shade slots on the right.
Steps: Show the crop preview flat, with one removable copy of each tile and thin outlines around four shade slots. > Carry copied tiles of the same shade to their matching slot, stacking them from the floor upward. > Keep the original fixed while the sorted columns stand on one baseline and compare their heights. [Remember]
Data: Illustration using removable copies of the running leaf crop.
Why here: Each tile is one pixel, its shade selects a slot and the height is the number of pixels with that shade.
Talk: The original layout stays unchanged while we sort copies. | The columns keep the counts while losing the addresses. | A real count can be done without moving the stored values.

## 97. `leaf-shade-distribution` topic 5, definition, 1.5 min (ends at 138)
**An intensity distribution tells how common each image level is.**
Text: In rows 3–6 and columns 3–6, 8 of the 16 squares have value 176. / Its share is 8 ÷ 16 = 1/2.
Labels: Simulation / Selected square / Level 176
Remember: Specify the image region when describing how common a level is.
Screen: The original leaf with a 4 by 4 selection frame. Beside it are four labelled shade trays for 16, 144, 176 and 208.
Steps: Trace the selected rows and columns, then move copies of all 16 squares into trays while the original stays on the left. > Highlight the eight 176 tiles and lift the selected count and total into the fraction. [Text 1] [Text 2] > Put the half-share tag beside the 176 tray and keep the other three trays visible. [Remember]
Data: Synthetic leaf crop, rows 3–6 and columns 3–6; shade counts 1, 3, 8, 4.
Why here: The selected square is small enough to count, preparing the graphical view of the entire image.
Talk: A distribution can use counts or shares. | One shade accounts for half this selected region. | Including the whole bench would change the distribution.

## 98. `why-count-bars` topic 5, why, 1.25 min (ends at 139.25)
**Why learn histograms? A camera can show the preview’s shades.**
Text: Sony’s FX30 guide describes counts by preview luminance. / The display changes with exposure compensation and can differ from the final image.
Labels: Schematic / Preview image / Count display
Screen: An FX30 camera silhouette, a preview pane and an unscaled example count-display outline with a preview label.
Steps: Show the camera preview pane feeding the count display and label both as preview, without drawing a measured exposure. [Text 1] > Move a schematic exposure-control index and highlight the link to the preview display, keeping the final-image icon separate. [Text 2]
Data: E29, Sony ILME-FX30 help guide; schematic interface.
Why here: The count display is a familiar tool students can interpret once they know what its axes mean.
Talk: Luminance is a light-to-dark quantity used in the preview. | The manual pairs end peaks with over- or underexposed areas. | The display gives evidence about the preview, which may differ from the saved image.

## 99. `shade-count-chart` topic 5, definition, 1.75 min (ends at 141)
**A histogram plots counts against value ranges.**
Text: For the 4 × 4 leaf region, shades 16, 144, 176 and 208 have counts 1, 3, 8 and 4.
Labels: Simulation / Shade code / Pixel count
Remember: A histogram gives counts by value, with no address information.
Screen: A horizontal 0–255 code ruler below an empty chart and a vertical count axis 0–8. Use unit-wide bins, with callouts for four nonzero bins.
Steps: Expose the full code scale and count axis, and show the four nonempty shade trays next to the chart. > Lift their stacks to the four corresponding code positions and mark the heights on the shared vertical axis. [Text 1] > Leave the remaining bins on the zero baseline and match the tallest column to its eight source squares. [Remember]
Data: Synthetic crop counts 1, 3, 8 and 4; chart bins centred on integer codes.
Why here: The movement from sorted tiles to labelled axes teaches how to read the bars rather than treating them as a thumbnail of the picture.
Talk: The horizontal location is a shade level. | The vertical height is the number of positions in the bin. | A wider bin could group several levels together.

## 100. `why-reading-histograms` topic 5, why, 1.25 min (ends at 142.25)
**Why interpret a histogram? A white plate should look light.**
Text: A National Park Service guide shows that a light subject can have many counts near 255. / Once highlight detail is clipped, it cannot be recovered from that image.
Labels: Schematic / White plate / Highlight end
Screen: A white plate outline beside a schematic count graph with an unnumbered height axis and a 255 endpoint on the value axis.
Steps: Place the white plate next to the schematic count display and shade the near-right range without drawing measured counts. [Text 1] > Draw a separate clipping symbol exactly at the right endpoint and leave the plate example fixed. [Text 2]
Data: E30, National Park Service museum photography guide; qualitative schematic.
Why here: The guide separates expected subject brightness from a real loss at the ends of the code scale.
Talk: The subject tells us what a plausible count pattern looks like. | Lots of bright values by themselves do not prove overexposure. | Clipping makes distinct inputs share the same stored endpoint.

## 101. `whole-leaf-or-region` topic 5, signal, 1.75 min (ends at 144)
**A dark peak can come from the background.**
Text: Full leaf image: 41 of 64 values are 16. / The selected 4 × 4 region has only one value of 16.
Labels: Simulation / Shade code / Pixel count
Remember: Read the histogram together with the subject and the region that supplied the counts.
Screen: Aligned 0–255 histograms with a common 0–44 count scale; upper uses the full leaf, lower uses the selected region.
Steps: Show the full image and build its four columns, highlighting the tall one at 16 while the bench tiles glow. [Text 1] > Close the selection frame on rows and columns 3–6, then move the four crop counts into the lower histogram. [Text 2] > Link the remaining lower bar at 16 to the hole, leaving both charts on the same vertical scale. [Remember]
Data: Synthetic leaf counts 41, 9, 10, 4 and crop counts 1, 3, 8, 4.
Why here: Comparing a region with its surroundings shows why interpretation needs the image and a region definition.
Talk: The bench accounts for forty of the forty-one dark squares. | The hole is the one dark square inside the crop. | The tall full-image bar is expected and does not establish poor exposure.

## 102. `why-expand-levels` topic 5, why, 1.25 min (ends at 145.25)
**Why learn contrast adjustment? An enhancement did not improve a test.**
Text: A 2022 eyelid-gland study compared two devices. Its contrast enhancement gave no statistically significant segmentation improvement in the reported comparisons.
Labels: Schematic / Image processing / Segmentation comparison
Screen: Two device icons, each feeding an evaluation card. Use no performance bars or example gland boundaries.
Steps: Show the two device symbols and place the enhancement card next to the study’s evaluation panel. > Connect the method to the comparison result card and leave its statement beside the two devices. [Text 1]
Data: E25, abstract and result table text, small meibomian-gland study.
Why here: The source gives a reason to test enhancement against task performance instead of judging appearance alone.
Talk: Segmentation means marking a region in an image. | The tested method was CLAHE, a local enhancement. | Our simple stretch is a separate operation illustrated on the leaf.

## 103. `stretch-leaf-range` topic 5, definition, 2 min (ends at 147.25)
**Contrast stretching spreads selected input levels across a wider range.**
Text: Map L = 16 to 0 and H = 208 to 255. / For input x = 144, output y = round(255 × (x − L) ÷ (H − L)) = 170.
Labels: Simulation / Input x / Output y
Remember: The chosen endpoints determine the scale of the stretch.
Screen: Paired 0–255 rulers with 16 and 208 pinned above and 0 and 255 below. Use the two jaws from the rubber band scene.
Steps: Move the 16 and 208 endpoint tags to their lower destinations and extend guide lines so their mapping remains visible. [Text 1] > Lift the 144 input and both endpoint tags into the formula, then move the answer tag 170 to the lower ruler. [Text 2] > Trace the original and new shade positions with separate lines and hold each end of the mapping steady. [Remember]
Data: Synthetic running leaf, uniform linear scaling using observed endpoints and rounding.
Why here: Unlike a gain chosen directly, this method calculates its gain from two selected levels.
Talk: L is the low input endpoint and H the high one. We map that chosen range to 0–255. | Round to the nearest stored integer. When exactly halfway, choose the higher integer. | Values outside the selected input range would clip at the destination ends.

## 104. `leaf-before-after-stretch` topic 5, before_after, 1.5 min (ends at 148.75)
**Stretching the leaf changes shades and keeps their positions.**
Text: 16, 144, 176 and 208 become 0, 170, 213 and 255. / The same squares carry the new codes.
Labels: Simulation / Original leaf / Stretched leaf
Remember: Intensity stretching changes values at existing addresses and cannot add missing detail.
Screen: Two identical-size leaf grids with common row and column guides, and paired four-chip shade legends.
Steps: Show the original above a matching copy and bring four labelled colour chips onto the edge of each grid. > Move each original chip to its mapped position on a second 0–255 ruler and update the corresponding lower cells together. [Text 1] > Trace the hole and one light leaf cell across the two views without moving their row or column. [Text 2] [Remember]
Data: Synthetic leaf with linear stretch outputs 0, 170, 213, 255.
Why here: The paired grids show exactly what an intensity remapping changes while keeping the comparison at one spatial scale.
Talk: Stretching makes the endpoint difference larger. The exact intermediate result 212.5 rounds up to 213. | It can also spread unwanted variation. | Judge whether the changed image serves the decision you care about.

## 105. `why-threshold-score` topic 5, why, 1.25 min (ends at 150)
**Why learn thresholding? NASA made two-value cloud masks.**
Text: A cloud-network score of 0–25 becomes non-cloud. / Scores from 26 to 255 become cloud in the archive’s mask.
Labels: Schematic / Network score / Non-cloud / Cloud
Screen: A 0–255 score strip and two mask-key squares. Distinct tick marks label 25 and 26.
Steps: Draw a boundary after 25 on the score strip and route the inclusive interval 0–25 to the non-cloud key square. [Text 1] > Route the rest of the score strip to the cloud key and keep the word score attached to the input axis. [Text 2]
Data: E26, NASA Johnson Space Center FAQ; documented threshold on network output.
Why here: A real mask shows that the same decision rule can be applied to different inputs.
Talk: The input is the network’s score image. | It is not a direct threshold on the photograph. | The threshold depends on the score scale and the archive’s goal.

## 106. `playground-height-bar` topic 5, analogy, 1.25 min (ends at 151.25)
**A height bar puts visitors into two groups.**
Labels: Below bar / At or above
Remember: A threshold turns a measured value into one of two classes.
Screen: A ride entrance with three marker silhouettes, an adjustable horizontal height bar and two holding lanes.
Steps: Show three visitors in one queue and lower the bar until the middle visitor is exactly level with it. > Move the shortest visitor to the below lane and move the visitor at the bar to the at-or-above lane. > Move the tallest into the same lane as the middle visitor, retaining all three height marks at the entry. [Remember]
Data: Illustration of a threshold rule with a specified equality case.
Why here: Height is input value, bar height is the threshold and each lane is a mask class.
Talk: The bar is a decision, independent of how much taller a person is once admitted. | An image has one value at each address. | State where equality goes before making the decision.

## 107. `threshold-leaf` topic 5, definition, 1.75 min (ends at 153)
**Thresholding assigns a class by comparing a value with a cutoff.**
Text: For input x and cutoff T = 160, output 1 if x ≥ T and 0 otherwise. / Here 144 gives 0 and 176 gives 1.
Labels: Simulation / Cutoff T / Input code
Remember: The cutoff and equality rule decide the class stored at every address.
Screen: A vertical 0–255 code ruler and a line at 160 beside the running leaf, with two angled paths to mask classes.
Steps: Lay the cutoff line at 160 and move the rule and its two return values onto the paths off the ruler. [Text 1] > Lift chips 144 and 176 from the leaf, send each along its path and return the two output tags to their source positions. [Text 2] > Point to the line itself and trace equality along the 1 path before leaving both outcomes visible. [Remember]
Data: Synthetic leaf threshold at 160, with inclusive high class.
Why here: Students see the comparison at a single addressed position before judging the whole mask.
Talk: The threshold is chosen for the task. | Our leaf shades lie on both sides. | Once a code is mapped to 0 or 1, its original shade cannot be read from the mask.

## 108. `leaf-mask-compromise` topic 5, before_after, 1.5 min (ends at 154.5)
**A cutoff can miss darker parts of the leaf.**
Text: At T = 160, 14 of 64 positions are marked 1. / The nine 144-valued leaf squares are excluded.
Labels: Simulation / Original leaf / Threshold mask
Remember: Choose the cutoff in the gap between background and object levels. Then check the mask against the picture.
Screen: Keep matching 8 by 8 original and mask grids aligned, with a gold outline on the nine original leaf cells at 144.
Steps: Show both grids with matching coordinates and step the cutoff line into its 160 position at the side. > Fill the mask’s 14 high-class squares and place the total beside the grid after the cells appear. [Text 1] > Outline the nine 144 squares on both views and hold their zero mask outputs alongside their original shade. [Text 2] [Remember]
Data: Synthetic running leaf at cutoff 160; counts 50 zeros and 14 ones.
Why here: The loss is visible in the image even though the original leaf boundary was clear at some dark leaf sites.
Talk: The hole stays excluded, which can be desirable. | Nine darker leaf cells also become zero, which matters if we want the whole leaf. | Check the mask against the intended class rather than counting its ones alone. | No leaf code lies between 16 and 144. A cutoff of 100 would mark all 9 + 10 + 4 = 23 leaf squares and still leave the hole out.

## 109. `why-change-image-size` topic 5, why, 1.25 min (ends at 155.75)
**Why learn resizing and cropping? Resizing affected recognition.**
Text: A 2021 ImageNet study found that learned resizing improved tested classification metrics over baseline resizing. / The downscaled images did not necessarily look better to people.
Labels: Schematic / Input / Baseline resizing / Learned resizing
Screen: One input thumbnail outline branching into two smaller thumbnail outlines and a study-finding card.
Steps: Send matching input thumbnails down the two method paths, keeping their output boxes the same size. > Show the study result near the learned branch without plotting performance numbers or inventing particular outputs. [Text 1] > Hold both smaller frames under the text about human appearance, with no invented visual ranking. [Text 2]
Data: E27, introduction and tables, Talebi and Milanfar; schematic method branches.
Why here: Task performance is a reason to think carefully about how we make a small input image.
Talk: The study compared resizing strategies. | Cropping is our adjacent teaching topic and was not tested in that result. | Compare the two operations using the same source picture.

## 110. `paper-frame-and-copy` topic 5, analogy, 1.25 min (ends at 157)
**A picture frame and a smaller copy keep different things.**
Labels: Window / Smaller copy
Remember: Selecting a region changes the area kept; making a smaller copy changes the number of positions used.
Screen: A printed leaf on a backing board, a four-sided viewing window, and a separate smaller tray marked for a copy of the whole scene.
Steps: Show the full print and have the empty window sit above the tray without obscuring any part of the print. > Lower the window over the central region so the surrounding print is covered and the part inside stays its original size. > Slide the window away and place a smaller copy of the full scene in the tray, with its boundaries still identifiable. [Remember]
Data: Illustration of selecting an area versus changing grid size.
Why here: Window edges select source coordinates. The smaller tray represents a new sample grid across the whole scene.
Talk: A paper copy can blur detail and a digital resizing rule can mix or repeat values. | The window itself introduces no new samples. | Look for which edges of the scene survive each operation.

## 111. `crop-central-square` topic 5, definition, 1.5 min (ends at 158.5)
**Cropping keeps a selected rectangle of the original image.**
Text: Rows 3–6 and columns 3–6 keep 4 × 4 = 16 values. / The hole moves from address (4,4) to (2,2) in the crop.
Labels: Simulation / Selected rows and columns
Remember: A crop keeps selected values unchanged and leaves the outside region out of the new image.
Screen: The leaf grid and an empty 4 by 4 grid beside it; mark row and column guides on both, starting at one.
Steps: Drop a rectangle on the four chosen rows and columns and move both counts into the multiplication line. [Text 1] > Slide the chosen squares to the new grid as a block and follow the hole across into its newly numbered location. [Text 2] > Dim the excluded outer region and trace the unchanged 16 value inside the relocated hole cell. [Remember]
Data: Synthetic leaf crop, original rows 3–6 and columns 3–6.
Why here: Moving the selected block as one object distinguishes new local coordinates from changed values.
Talk: All sixteen copied numbers stay as they were. | The address origin is now the upper-left of the crop. | Keep the original coordinates if a later decision needs a location in the full scene.

## 112. `resize-the-grid` topic 5, definition, 1.75 min (ends at 160.25)
**Resizing creates a grid with a different width or height.**
Text: Nearest-neighbour enlargement from 4 × 4 to 8 × 8 repeats each source cell into 2 × 2 output cells.
Labels: Simulation / 4 × 4 crop / 8 × 8 enlargement
Remember: Resizing changes the sample grid. Enlargement does not acquire extra observations.
Screen: Place the leaf crop and a matching physical-size destination square with twice as many grid divisions in each direction.
Steps: Set the four-by-four crop against the new grid and highlight the matching field boundaries before copying any of the numbers. > Copy one source square to its nearest output positions, then repeat across the grid to form two-by-two blocks. [Text 1] > Follow the original hole value into its four destinations and keep them bracketed as one original reading. [Remember]
Data: Synthetic running leaf crop enlarged by integer replication.
Why here: This gives a precise resize method and shows why extra output cells are not extra observations.
Talk: Other methods blend values instead of copying one nearest value. | The crop position here stays fixed while the number of cells changes. | Enlargement adds no new detail.

## 113. `same-counts-different-picture` topic 5, limits, 1.25 min (ends at 161.5)
**The same histogram can describe different pictures.**
Text: Moving values to new positions leaves their counts unchanged. / A count plot alone cannot locate the hole.
Labels: Simulation / Original crop / Rearranged crop
Remember: A histogram can compare shades, but the picture is needed to locate or trace shapes.
Screen: Two 4 by 4 grids with one shared count chart below; prepare a swap between crop r2c2 and r2c3.
Steps: Show the original crop and its shade counts, then copy all sixteen tiles directly to the right-hand grid. > Swap its two marked neighbours while the shared chart stays fixed, so the dark cell moves to another address. [Text 1] > Connect the two hole addresses to the same count at level 16 and hold both connections. [Text 2] [Remember]
Data: Synthetic crop with a swap of 16 and 208 at crop r2c2 and r2c3.
Why here: A single swap is a proof by example that addresses cannot be recovered from counts.
Talk: Both images have one square at 16. | The position of that square changed. | Use the image or a location-preserving representation when shape matters.

## 114. `applications-outline` topic 6, outline, 1 min (ends at 162.5)
**Choosing an image**
Text: Start with the decision, then keep the spatial detail, levels, colour and timing it needs.
Screen: Blue panel with all six topical cards full strength. Rover, inspection tray and field strip sit on the expanded final card.
Steps: Show the six cards and lightly outline the route from sensors to the final decision card. > Move the rover and inspection icons from the card into an empty work tray as the takeaway appears. [Text 1]
Data: Illustration of use cases.
Why here: A return to the route frames applications as design decisions rather than a list of products.
Talk: Start by stating what the operator or system needs to decide. | Then name the missing information that could spoil it. | The six cases emphasise different representation choices.

## 115. `decision-first` topic 6, goal, 1.25 min (ends at 163.75)
**A useful image preserves the evidence for a decision.**
Text: Choose detail for the smallest feature, levels for the weakest useful difference, and a sequence when movement matters.
Labels: Decision / Needed evidence / Representation
Remember: Choose the representation after identifying the feature or change that the job needs to see.
Screen: An empty decision card above three field cards showing feature width, codes and frame sequence, then three matching paths to format choices.
Steps: Place the decision card at left and bring the three evidence cards from the route into the centre. > Match each evidence card to the corresponding image choice while leaving the others available. [Text 1] > Put a small verification tab where the chosen representation meets the original decision. [Remember]
Data: Illustration of the selection criteria.
Why here: This is a reusable method to apply in each case even when the source doesn't specify an exact capture setting.
Talk: Ask what has to remain visible for the decision to work. | This determines which dimension or intensity property to preserve. | When no value is given, describe how to choose it.

## 116. `why-robot-vision` topic 6, why, 1.5 min (ends at 165.25)
**Why learn robot vision? Perseverance drove around a rock.**
Text: On Mars in July 2023 the rover identified and avoided a 35 cm rock. / It builds an onboard terrain model from navigation-camera images.
Labels: Schematic / 35 cm rock / Terrain model
Screen: Plan-view rover and rock with a gently curving schematic path; inset contains stacked navigation-image outlines and a terrain grid.
Steps: Place the rover and outlined rock on the schematic map, show the width label and draw the reported avoidance as an unscaled path. [Text 1] > Move copies of navigation-image outlines into the terrain model inset and keep actual path geometry unspecified. [Text 2]
Data: E11, JPL account of 15 July 2023 drive; path and terrain inset are schematic.
Why here: The case puts a physical obstacle between capturing an image and deciding where to move.
Talk: The report gives the rock width. | NASA describes the rover’s onboard terrain model. | We will reason about which representation keeps an obstacle useful to navigation.

## 117. `rover-design-choice` topic 6, apply, 1.5 min (ends at 166.75)
**Which representation helps a rover judge a raised obstacle?**
Text: Use successive paired views to estimate depth. Greyscale can preserve usable shape and shade without needing colour. / Set spacing and bit depth to keep the smallest obstacle and dim details visible.
Labels: Design example / Paired views / Depth grid
Remember: Obstacle avoidance needs space and depth information refreshed as the vehicle approaches.
Screen: Two schematic navigation views of a test block over a ground grid, feeding an elevation card and a short sequence queue.
Steps: Show one greyscale view with a raised block merging into the ground outline, then hold it fixed as a second viewpoint appears. > Trace the offset of a marked corner into a depth cell, then move a second pair into a queue for the approaching vehicle. [Text 1] > Set a detail bracket on the smallest block and a shade difference on the scale, keeping both linked to a verification image. [Text 2] [Remember]
Data: Schematic design exercise linked conceptually to E11, with no claimed rover settings.
Why here: The application compares what one still view carries with a spatial depth estimate updated during movement.
Talk: This is our representation choice, with no claim that NASA used these settings. | Greyscale suits the proposed shape task if lighting preserves the relevant details. | Test near and far obstacles.

## 118. `why-product-inspection` topic 6, why, 1.25 min (ends at 168)
**Why learn product inspection? A camera-module test ran in a factory.**
Text: A 2024 study reported 99.811% sensitivity and 0.01578 s processing time under its evaluation conditions.
Labels: Schematic / Camera module / Sensitivity / Processing time
Screen: A module-shaped outline in a test tray, feeding two separate reported-result cards.
Steps: Show the module outline in the tray and bring the two measured-result cards beside it without drawing test decisions or rejection rates. [Text 1] > Connect each result card to its own named metric and leave the module station still.
Data: E21, study abstract, factory setting with workers operating the system.
Why here: The metrics show why an inspection task needs an image that serves both detection and line timing.
Talk: Sensitivity describes the ability to find the target cases. | The processing time is from the study’s evaluation. | The source does not prescribe settings for a new defect.

## 119. `inspection-design-choice` topic 6, apply, 1.5 min (ends at 169.5)
**Which image would show a small scratch on a fixed part?**
Text: Start with a still greyscale image under fixed lighting. / Sample across the scratch and preserve its shade difference. Keep colour if defects depend on it.
Labels: Design example / Smallest scratch / Fixed light
Remember: One still image works when it preserves the relevant defect reliably.
Screen: A flat test part with a fine line, lamp and two stacked sampling overlays. Include two brightness chips beside the scratch.
Steps: Hold the lamp and part still while one capture sheet slides into the station over the surface detail. [Text 1] > Compare how many cells cross the scratch and how its shade differs from nearby material, then light a colour option card. [Text 2] > Pin the selected representation to a spare test part rather than promising a measured pass rate. [Remember]
Data: Schematic scratch inspection design exercise; not the reported E21 test defect.
Why here: The still image is a defended choice for a fixed part, and the fallback to colour depends on the actual cue.
Talk: Watch line timing, but choose detail based on the smallest failure you need to see. | Fix or test illumination before choosing bit depth. | Use a video sequence if the defect only appears during motion.

## 120. `why-surveillance-evidence` topic 6, why, 1.5 min (ends at 171)
**Why learn surveillance image quality? A wrong match led to an arrest.**
Text: In 2020 Detroit police relied on an incorrect face recognition result and wrongfully arrested a man. / A 2024 settlement forbids arrests based only on such results.
Labels: Schematic / Incorrect result / Independent evidence
Screen: A neutral security-camera icon sends a blank thumbnail to a result tile. Place the settlement card below a later review gate.
Steps: Move the blank thumbnail into the result tile and attach the incorrect mark beside a factual text panel about the arrest. [Text 1] > Open the separate 2024 settlement card and add an independent-evidence requirement at the decision gate. [Text 2]
Data: E52, ACLU press release and settlement summary; schematic with no face or name.
Why here: The case ties representation quality to the limits of what should be inferred from a match.
Talk: The settlement summary mentions lower-quality images or security footage. | No identity is displayed or discussed. | Our design example next is about retaining enough context for a human to check a scene.

## 121. `surveillance-design-choice` topic 6, apply, 1.5 min (ends at 172.5)
**Which representation preserves context for surveillance review?**
Text: Keep the original time sequence and record its frame rate. / Choose views and levels that keep relevant scene details visible. Treat a match as a lead requiring independent evidence.
Labels: Design example / Original sequence / Detail review
Remember: Preserve source frames, context and timing so a reviewer can evaluate the available evidence.
Screen: A row of wide doorway scene frames on a time ruler. One review crop hangs below a frame with its original address linked.
Steps: Slide the frames onto their time marks and keep one continuous guide through the complete scene sequence. [Text 1] > Lift a detail crop into the review tray and connect it to the original frame while exposing a separate evidence slot. [Text 2] > Hold the original and crop together with space for human review before the decision card. [Remember]
Data: Schematic retention and review example, not a reconstruction of E52.
Why here: Keeping temporal context and provenance makes the limitations of a small crop or candidate match visible.
Talk: Greyscale can support a shape or motion task; keep colour when it matters to a cue. | Resolution, lighting and motion blur constrain what the camera captured. | A recognition match alone is insufficient to verify identity.

## 122. `why-crop-monitoring` topic 6, why, 1.5 min (ends at 174)
**Why learn crop imaging? A trial sprayer used less herbicide.**
Text: Ten maize field trials in 2023 and 2024 saved 25% herbicide on average with a camera-controlled sprayer. / Yield and weed control did not differ from whole-field spraying.
Labels: Schematic / Targeted spraying / Whole-field spraying / Average saving
Screen: A schematic camera boom and two comparison cards. Use a single 25% savings marker with no per-nozzle reconstruction.
Steps: Slide the camera icon onto the boom and move a 25% label to the average-saving card beside the ten-trial bracket. [Text 1] > Set the two comparison cards side by side and reveal the reported yield and weed-control finding beneath them. [Text 2]
Data: E18, abstract reporting 10 trials and range 2% to 73%; schematic sprayer.
Why here: The field decision is visible as a treatment choice that depends on recognizing plants.
Talk: The average summary covers both reported years. | Saving varied across the trials. | The next slide chooses cues that could distinguish vegetation for a moving sprayer.

## 123. `field-design-choice` topic 6, innovate, 1.5 min (ends at 175.5)
**Which image lets a moving sprayer distinguish small weeds?**
Text: Keep colour if it separates plants. Sample across the smallest weed and preserve shade differences. / Check the timing between each frame and the sprayer.
Labels: Design example / Crop / Weed / Treatment timing
Remember: A moving sprayer needs a plant cue and timing that links image to action.
Screen: A split field-view and moving boom, with a colour frame sequence and target marker waiting beside a time ruler.
Steps: Show a frame from above the plants with two shape outlines retained, and move its target marker through shape and colour checks. [Text 1] > Carry the marker from a timestamp to the boom position along the time ruler, leaving the decision visible. [Text 2] > Hold the colour card up against a changing-light icon and keep an evaluation tray beside the predicted target. [Remember]
Data: Schematic design choice inspired by E18; no asserted experimental imaging or nozzle settings.
Why here: The scene ties captured plant features to when a changing position becomes actionable.
Talk: Simple colour can be helpful, but overlap and lighting can make it unreliable. | Consider extra wavelength bands when RGB cannot separate useful cues and verify the gain. | Choose the frame rate from motion and available reaction time.

## 124. `why-thermal-reference` topic 6, why, 1.5 min (ends at 177)
**Why learn thermal imaging? A reference changed bench readings.**
Text: FDA bench tests of two thermographs found differences up to 0.97 °C without an external reference and 0.11 °C with it.
Labels: Schematic / Without reference / With reference / Difference (°C)
Screen: Two horizontal bars on a 0–1 °C scale next to a symbolic bench reference and instrument.
Steps: Show the two device outlines on the bench and place empty bar tracks at zero on the shared difference axis. > Extend each track to its reported maximum difference and attach the reference symbol to the 0.11 °C condition. [Text 1]
Data: E7, FDA 2023 poster abstract, bench tests of two devices under study conditions.
Why here: The physical reference shows why a thermal picture needs meaningful measurement units and calibration.
Talk: These reported differences come from bench testing, with no patient outcomes. | Simulations were reported separately by FDA. | Consider how the actual temperature values should be stored.

## 125. `thermal-design-choice` topic 6, apply, 1.5 min (ends at 178.5)
**Which image would preserve temperature differences?**
Text: Keep a calibrated 2-D temperature array and its units. Use sufficient bit depth to record the differences and enough pixels to locate the surface region. / Display colours can help a reader find it.
Labels: Design example / Surface region / Temperature values / Display palette
Remember: Store calibrated temperatures for measurement and use the palette as a display aid.
Screen: A schematic surface region over a calibrated number grid, linked to a separate palette strip with a units badge.
Steps: Trace the selected region into the stored array and attach the unit and calibration badge to the numbers. [Text 1] > Switch the separate display palette and redraw the coloured preview while holding the underlying grid fixed. [Text 2] > Point at the unchanged stored reading and mark the chosen surface location across both views. [Remember]
Data: Schematic calibrated thermal representation without patient readings or specified thresholds.
Why here: Showing the palette change isolates what is stored from how it is displayed.
Talk: The calibrated values are the evidence for temperature comparison. | A useful scale and instrument setup matter in addition to the number of bits. | A surface temperature image is not a diagnosis.

## 126. `why-ai-object-cues` topic 6, why, 1.25 min (ends at 179.75)
**Why learn image cues? A model can prefer texture over shape.**
Text: In a 2019 study, ImageNet-trained networks favoured texture in images with conflicting texture and shape. / A ResNet-50 learned more shape-based representations after training on altered images.
Labels: Schematic / Texture cue / Shape cue / Training images
Screen: A generic shape outline and an unrelated hatch pattern, with two unscaled result labels, no invented class prediction.
Steps: Layer the hatch pattern within the shape outline and attach the reported texture preference beside the initial training card. [Text 1] > Replace the training-image card in a second branch and reveal its more shape-based representation label without showing a guessed score. [Text 2]
Data: E8, paper abstract; schematic cues, no percentage or individual model prediction.
Why here: It explains that the representation and training examples together influence what a model learns to use.
Talk: The study compared controlled conflicts in image cues. | The same architecture could learn a different preference. | A new recognition task needs tests where plausible cues disagree.

## 127. `ai-design-choice` topic 6, innovate, 1.5 min (ends at 181.25)
**Which image representation keeps the cues a recogniser needs?**
Text: Keep colour when it distinguishes classes. Keep enough resolution and levels for shape and texture cues. / Test on fresh images where the usual cues disagree.
Labels: Design example / Shape cue / Texture cue / Held-out test
Remember: Evaluate a recognition system on images that test whether it uses reliable cues.
Screen: A set of schematic two-dimensional object images in a preparation tray and a separate test tray with conflicting cues.
Steps: Carry the shape and texture markers from the examples to two different regions of an input image without changing its captured values. [Text 1] > Put a new conflicting-cue picture in the test tray and display empty result slots for the two tested representations. [Text 2] > Hold the training and test trays apart while the representation choices remain visible above them. [Remember]
Data: Schematic recognition design exercise, with no measured gain or model output.
Why here: This turns the research observation into a design check students can explain without choosing unsupported specifications.
Talk: A still image is a suitable starting point for this still-object task. | Motion cues would require a sequence. | Verify the representation on examples collected after choosing how to prepare it.

## 128. `six-image-choices` topic 6, apply, 2 min (ends at 183.25)
**Six decisions call for different image representations.**
Text: Robot: paired video for depth. Inspection: greyscale still for shape. / Surveillance: original video for context. Crops: colour frames for plant cues. / Thermal: calibrated temperature array. Recognition: still images preserving relevant cues.
Remember: Choose dimensions and values to preserve what the decision needs to see.
Screen: One vertical comparison strip with six recognisable icons and a revealed line attached to each pair of adjacent cards. Icons and previews remain readable on phones.
Steps: Start with six outline icons in their route order and tie each one to a small decision mark without showing the answers yet. > Pop in the robot and inspection images, pairing depth cues with the rover and the fixed scene with the test tray. [Text 1] > Reveal the timed surveillance strip and the colour plant frames, keeping their different goals visible. [Text 2] > Bring in the calibrated grid and still-object cue picture, and tighten an outline around the task choice in all six. [Text 3] [Remember]
Data: Schematic comparison of the six teaching choices; illustrative settings.
Why here: The comparison makes changing the representation a reasoned choice students can transfer to new applications.
Talk: These choices follow the teaching examples. | Across all six, set spatial resolution and bit depth using the smallest useful feature and weakest useful difference. | The same application could justify a different option if the cue or operating conditions changed.

## 129. `application-verification-limit` topic 6, limits, 1.5 min (ends at 184.75)
**An image decision is limited by the information it receives.**
Text: Check missing details, weak differences, unreliable colours and gaps in time. / Compare borderline decisions with independent evidence.
Labels: Original image / Decision / Independent evidence
Remember: When a decision depends on a weak or missing cue, verify it against another source of evidence.
Screen: A path from a shaded image grid through a decision card. Its input side has four removable inspection flags and the output has a review tray.
Steps: Show the full path with a blank decision and keep a set of scene cues aligned above the image grid. > Place the four flags where feature width, shade level, colour cue and timing can be lost, while leaving their addresses visible. [Text 1] > Send a borderline decision into the review tray beside its independent check and keep the original image accessible. [Text 2] [Remember]
Data: Illustration of verification across intelligent imaging tasks.
Why here: The closing topic limit connects the limits of stored data to the limits of what should be claimed.
Talk: Review the smallest feature and weakest difference first. | Missing colour or time can matter as much as small pixels. | A higher-confidence verdict needs evidence that the representation actually preserves.

## 130. `keep-the-needed-cue` topic 0, close, 1.25 min (ends at 186)
**Keep what the decision needs to see.**
Text: First name the feature. Then check whether capture and storage still show it.
Labels: Simulation
Screen: The running leaf returns next to the coarsely sampled view. A bracket marks the hole in the original while the second view shows its retained sample addresses.
Steps: Show the original leaf and outline its hole with the same guide marks used in the first topic. > Bring in the coarser view and trace its retained addresses until the empty place for the hole becomes clear. [Text 1] > Return the view to the original leaf and leave the chosen feature circled as the final image.
Data: Synthetic leaf and its odd-row, odd-column selection.
Why here: Returning to the opening object lets the last decision be checked directly on the picture.
Talk: The hole is the same small feature we started with. | Its loss is explained by a specific recording choice. | The same question applies when the feature is a weed, defect, obstacle or temperature difference.
