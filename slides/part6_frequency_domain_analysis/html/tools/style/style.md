# Drawing style: flat, clean, line-drawn (the lecturer's decision; it overrules every other remark on looks)
The first attached picture, `tools/style/reference.png`, shows three moments of a slide the lecturer likes. Take only its **flat drawing style**, not its content, layout or way of telling. The second picture is explained under time series. Any further pictures show your own scenes as they are now.

**Look**
- Flat fills only. No gradients, no metal shine, no 3D, no perspective, no blur or glow. Objects are seen straight from the side or the front.
- Every object: pale fill (`s.pale` or `s.card`) with a clean, rounded outline in `s.line`, about `s.label * 0.07` thick; inner details thinner. Depth comes only from a second flat tone (`s.pale` beside `s.card`) and at most one soft flat shadow below (`s.edge`).
- Strong dark parts in `s.deep` or `s.ink` (roof, phone frame, motor base), active parts in `s.mid`. **Orange is rare:** only the one point or part to look at.
- The canvas already lies on a pale blue stage (`s.sky`). White cards (`DspKit.card(s, box)`) are there when a graph or a picture needs one; many scenes are better without: a landscape, a road or a wave may fill the whole stage.
- A word that lies on a drawing gets a small white plate, `DspKit.plate(s, text, x, y)`; elsewhere plain text is enough. Helper lines are thin and dashed.
- Objects stay detailed and recognisable: windows, braces, bolts, fins, a small person with head and hair. Simple is not empty.

**Way of telling: free and organic**
The lecturer wants no two slides built alike; 130 slides on one pattern would be boring. The flat style is the only thing they share.
- Let the idea of the slide decide the composition, the viewpoint and the kind of change. Ask first: what would this look like in the world, and how would it naturally move?
- Vary on purpose: a wide landscape, a close-up, a cut through a machine, a journey across the stage, two things side by side, one large object, a graph that grows out of its object, a ring, a stack, a zoom from far to near, a chain of causes. Do not fall back on "object left, graph right" or on boxes in a row.
- The change may be a build-up, a transformation, a comparison, a zoom, a failure and its cure, a repeated cycle: whatever explains best.
- Organic motion: things swing, ripple, roll, settle and overlap in time like in nature; not everything starts and stops together or slides in the same way.
- Still true for all: the motion explains, cause and effect are connected, one place to look at a time, and an object that returns on another slide keeps its look.
- **Time series: a plain graph is welcome.** When the slide is about the signal or its spectrum itself, no object has to be invented. Use a clean graph on a white card as in the second attached picture, `tools/style/timeseries.png`: stems or a trace running from left to right, a clear zero line, dashed level lines, each series named in its colour, two series stacked to compare, results in small value boxes. It keeps moving, and text keeps the kit's size (the picture's text is too small). Draw an object only when it explains where the signal comes from.
- Begin each scene file with one comment line, `// composition: ...` (at most 15 words: viewpoint, arrangement, kind of change). Below you may find the lines of finished scenes; choose something different from the neighbours.
