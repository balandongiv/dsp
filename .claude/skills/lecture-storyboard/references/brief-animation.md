<!-- Optional since 2026-12-30: only when the lecturer asks for Astra by name. The section "How things move" holds for every HTML build.
Fill the parts in <angle brackets>. Save as agent_board/handoffs/<part>-astra-animation.md. Model gpt-6.3-astra, level low.
Why the brief looks like this: references/astra-prompting.md. Keep it short: goal, audience, limits, test. Do not add style advice. -->
# Design the animations of <PART>

**Goal.** Animations that are interesting and informative: students want to watch, and the motion itself explains the idea.
**Audience.** Physics undergraduates who do not program; many read English as a second language. One lecturer steps through each slide with the arrow key on a large screen.
**Result.** Every row describes one scene that a web developer builds in SVG, canvas or WebGL (examples, not requirements) without asking you anything.
**Success test for each slide.** Play it in your head without any words. Can a student say what changed and what caused it? If not, find another scene.

**Read:** `slides/<PART>/storyboard/draft.json`, topic by topic; for `why` slides their entry in `evidence.json` with its `check_note`; section 3 and "The animation is part of the claim" in `.claude/skills/lecture-storyboard/references/storyboard-rules.md`. <OTHER INPUTS OF THIS PART>

## Yours to decide
The whole scene: objects, setting, viewpoint, staging, movement, rhythm, sliders. The present scene is only a suggestion. Fields: `visual`, `animation`, `controls`, `format`, `labels`, and `rationale`, `talk`, `data` where the new scene needs it.
For each concept think of three clearly different scenes, then write only the one that explains best. When a scene does not work, change the approach. If you disagree with a row or with this brief, say so in `notes.md` with the reason.

## Fixed
- ids, order, topic, kind, concept, stage, minutes, plan_refs, evidence, headline, text, remember and all numbers.
- **No invention; the lecturer calls it a serious offence.** On a slide with a source the motion shows no value, event, order of events, alarm, rescue or detection that the source does not report. It keeps the label "Schematic".

## How things move
- **Real physics.** Mass, contact and cause are visible: a ball rolls without slipping on its ring, a foot stays planted until the next step, a struck bell rings down, a heavy thing starts and stops slowly. What does not move stays exactly in place.
- **Cause first, then effect**, close enough together to be seen as one event: the ball meets the notch, the housing jumps, the trace jumps.
- **Object and signal are one system.** What the object does now is what the trace draws now.
- **One place to look.** The rest continues quietly. Slow the motion down until it can be followed, and say by how much.
- **One signature movement per scene**, one turn: a contrast, a race, a value that jumps or refuses to move. Neighbours use different ones. An object that returns in a later slide keeps its look and its job.
- In formulas the numbers leave the moving picture, take their places, and the result lands back on it.
- **Flat 2D, no 3D look, gradients or metal shading** (house rule H25). Only this style is shared: composition, viewpoint and storytelling differ from slide to slide and feel organic. Exception: a slide about a time series may be a plain running graph.

## How to write a row
- `visual`: objects, places, sizes relative to each other, axes with units and ranges, values. Last sentence: "Moves: ..." (what moves all the time, direction, speed).
- `animation`: 3 to 5 steps, one per key press. Each names what moves, from where to where, in about how many seconds, what it causes, and the state in which it holds or keeps running so that students can look.
- `[Text n]` once each and in order; `[Remember]` in the last step (`why` slides have none). At most 6 labels; headline, text, labels and remember together at most 60 words.
- Not accepted: a step whose only event is a card, tag, label or text that appears; movement that is only decoration.

<TRAPS AND SHARED NUMBERS OF THIS PART>

## Stages; you may be cut off
Folder `slides/<PART>/storyboard/astra_animation/`. **Look there first**; continue with the first missing topic. Per topic write `topic_<n>.json`: a JSON list with the **complete** slide objects of that topic in order (cover, roadmap and outlines unchanged), then one line in `progress.md`.
**This run:** <PILOT: only topic N, then stop | all remaining topics; the manager's remarks on the pilot are in pilot_remarks.md>
<CHECK COMMAND PER TOPIC>
Then watch each scene once more in your head, frame by frame: does anything slide, jump or appear without a cause? Repair it.
Write nothing outside this folder, do not edit `draft.json`, do not commit. Finish with the strongest scenes, the hardest to build, and what you could not complete. Follow `agent_board/PROTOCOL.md`.
