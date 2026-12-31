# Each slide has its own composition and its own way of telling

The lecturer: "flat style stays fixed, but each slide gets its own composition and way of telling. We need to ensure all the slides are organic instead of having a fixed design, which will be boring."
This stands above any older sentence that asks for one shared layout. "Text left, panel right, Remember box below the text" is one possibility among many, not the default.

## Fixed: the hand that draws
Flat 2D style and palette (`STYLE_2D.md`), Inter, house frame, headline position and size, topic name in the top row, text sizes and floors, safe areas (words and pictures to 80 %, never past 90 %), arrow keys and steps, play controls joined to the scene, true numbers, continuous motion, words of the storyboard. The remember line always keeps its word "Remember" and its colour, so students find it; its **place** follows the composition.

## Free: everything else
**Start from the idea, not from a layout.** For each slide answer first: what is the one thing the student should see happen? What is its natural shape: a journey (wide), a rise (tall), a balance (two sides), a cycle (round), a zoom (small into large), a pile, a queue, a cut through a thing? That shape becomes the composition. If a slide could swap its content with its neighbour and nobody noticed, think again.

Ways to compose (mix, and invent others):
- the scene runs over the full width, with the words in its calm areas: in the sky, on a wall, beside the hero
- one large object as hero, cut at the edge of the scene, with words along its contour
- a road, belt, river or tape through the whole slide; each step of the text stands where the thing arrives
- the signal itself is the ground on which things stand, roll or climb
- a tall scene beside a wide one; a small overview with a large lens over it
- a formula as a machine: samples enter at one end, the value leaves at the other
- two worlds, one above the other or left and right, with the same event at the same moment
- a round scene with the time running around it
- no panel border: objects stand directly on the slide; or a full panel; or several small ones of different size

Ways to tell (mix, and invent others): follow one sample on its journey; the same event seen by two observers; build it, then break it; from far to near; cause first, then trace; trace first, then reveal the cause; a race; a hand-over from person to person; before and after by a moving divider; one thing goes wrong in a calm scene; the student's own body or room as the scale.

## House rule H25 (read `C:/Users/balan/.claude/rule/slide_design_rule/05_animation_and_progressive_disclosure.md` section 4)
It is the same decision as this file and wins if they differ. Two points to use:
- **Objects stay detailed and recognisable** (fins, bolts, windows, hair). Flat does not mean an icon or an empty box.
- **A slide about a time series may be a plain running graph** on a white panel, without object or story, and several slides may share that design: `style_reference/time-series-graph.png`. Choose it for `signal` slides and formulas on samples when the graph is the message. Do not force an object into it. The limits on repeated compositions below do not count these graph slides, but `why` and analogy slides always get their own scene.

## Still a good slide
Organic is not random: one clear focus, one reading path, calm space around the hero, the event easy to find in the first second. Words stay readable on their ground (plain area or a white plate) and never cover the moving part that matters. The step order is the reading order. On a phone the slide becomes a simple column: headline, scene, words.

## Work with a plan
1. Before drawing, read `compositions.md` (all slides made so far) and add one line per slide of your batch: `| id | the one thing to see | shape | where words and scene are | way of telling |`.
2. **Look at the plan as a sequence.** No two neighbours share a composition, and none appears more than twice in a batch or more than in about one of eight slides of the whole part. Slides of one concept (why, analogy, definition, signal) may share the object, so that students recognise it, but show it from another distance or in another role.
   Seen and rejected: a full-width box with the text line on top and Remember along the bottom on every slide. That is a template too.
   Plan the **last** step first, where all words are present, at 48 px; if words and scene do not fit, let the scene change (one view leaves, another comes) and do not shrink it.
3. After the pictures: `contact.jpg` with all slides of the batch side by side, small. If they look like one template, redesign the most similar ones.

## Technique
A page made by `make_slides.py` is a starting point. You may move and regroup its elements, use several canvases or SVG, and set the layout in the slide's own class; keep the words, `data-step`, ids, `data-panel` on the element that carries the controls. Put shared **objects** into the kit, not shared **layouts**. Drawing functions take position and size, so that a bearing can be 150 px or 900 px.
`shoot.py` checks the old column layout; change it so that it checks what counts everywhere: words inside the safe area, no words over other words, no words over a part marked as important, controls above 90 %, nothing cut, something moves.
