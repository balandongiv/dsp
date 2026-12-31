# Picture scenes: the same quality from every provider

Decided by the lecturer on 2026-12-30: the Gemini Helium slides are the **minimum**, whoever draws. `assets/scene_reference/reference.png` shows them; each has its three files beside it.

## Why the quality differed
Gemini and ChatGPT Sol had the same storyboard and direction. Gemini got one self-contained drawing brief and drew an SVG of 122-190 shapes (31-41 KB per slide). Sol got ten rule files and a canvas kit with ready objects, and wrote 2-3 KB per slide. So: **same brief, same format, same minimum for all.** Never send a picture slide through the canvas kit.

**Tested on 2026-12-30:** the same Sol, medium, with this brief drew the electric car with 143 shapes and 25 KB instead of a 2-3 KB sketch. Much better than before, but the wheels stood above the body, and that is easy to miss: compare the outline of a known object with a real one before accepting. Gemini's later car had the right proportions and replaced it. So the brief works; the picture check is still necessary.

## Which slides
`why` slides, analogies, machines, people, places: a scene as described here. Signal, formula and definition slides with running samples: canvas with the deck's motion kit (exact values matter there, and a plain graph is allowed by H25).

## Steps
1. **Composition (Claude).** One paragraph per slide in `slides/<part>/html/scenes/directions.json` (`{"id": "..."}`). Bold hero first, then where it stands in slide pixels, what is cut by the edge, where the sentences stand, what moves and why. Name real parts of the objects. No two neighbours alike. This paragraph decides more than the choice of the model; without it every provider falls back to a template.
2. **Brief.** `scene.py brief <part> <id>` for chat providers, with `--files` for agents that write files (Codex, Claude). Do not add house rules or long reading lists.
3. **Draw.** One slide per chat. For Codex at most three slides per run; more make each one thinner.

   | Provider | How |
   |---|---|
   | Gemini | `gemini_scene_queue.py <part> 9341,9342,9343 <id> ...`: Neon Medium first, then Helium High (lecturer's order). The drawing must come as a JavaScript string: an SVG block becomes a preview that cannot be read |
   | ChatGPT Sol | `run_codex.ps1` with a handoff that only names the `prompt.md` files; level medium |
   | Claude, others | the same `prompt.md`; the answer goes into `jobs/<id>/out/` |

4. **Check.** `scene.py check <folder> <id>`. Every `RETURN` line goes back word for word.
5. **Look.** `scene.py apply` into a **copy** of the deck, photograph the first and last step at 1920x1080, and lay them beside `reference.png`. The numbers can be met by a poor drawing; the picture decides.
   After adding slides to the deck run `audit_projection.py` once on a copy. Found this way in the first round: labels under 40 px, picture lower than 80 %, play strip not joined, labels unreadable on phones. `scene.py` and `assets/scene.css` now take care of all four.
6. **Return or accept.** At most two returns with exact remarks ("the car has no doors, the battery floats"), then give the slide to the next provider. Never accept a slide because it is the third try; tell the lecturer instead.

## Lessons from Part 6 (60 picture slides, 2026-12-31)
- **`scene.py check` does not see words that meet.** About one slide in four passed it and still had sentences on each other, on a label or on the drawing. After every batch run `scripts/photos.py <deck index.html> <ids> --out <folder>`, then look at the pictures. A label still sliding in may be reported; that is no fault.
- **Give each sentence its real height.** Most collisions came from a sentence that needed one line more than planned. A body line is 54 px high; count the lines at the given width and leave one line free below. A wider box is often the better repair than a smaller gap.
- **Repair small faults yourself** in `layout.json` or `scene.svg.js` (move a sentence, widen a label box). Send a slide back only when the drawing is weak.
- **Graph slides:** the curve appears within 0.5 s, never after 2 s of empty axes. The main drawing fills the stage; a table or bar of one label height is a miniature and goes back.
- **A result the source does not give is left out**, also in the drawing: mark positions, not invented heights.

## Judge the picture (all must be yes)
- Would it look at home between the four reference slides, or is it the simplest of the five?
- Can one name every object without its label? Are parts, proportions and contact with the ground right?
- Is there one hero, large, and calm room for the words? Is nothing cut, squeezed, or on a line?
- Does the main movement show the cause? Take two pictures 0.5 s apart: what changed?
- Does each step show only what its sentence says, and nothing of a later step, not even pale?
- Is every value from the storyboard, and nothing invented?
- 30 frames per second or more, no script errors, all sentences word for word.
