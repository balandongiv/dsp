# Storyboard rules

Sources, strongest first: the lecturer's instruction for this part, this file, `~/.claude/rule/slide_design_rule/00_house_hard_rules.md`,
`teaching_philoshphy_dsp.md`, the lesson plan. The students are undergraduates who do not program and see essential equations only.
Write plain English for second-language readers.

## The lecturer's decisions

These come from the lecturer's corrections on Part 4 and hold for every part. Do not reopen them.

| Decision | What it replaced |
|---|---|
| Per subtopic: reason to learn it, animated analogy, definition with basic maths, signal | slides that only named a term |
| A section "Why should I learn <topic>?" opens the lecture, and every subtopic has its own, different reason | one general motivation, unconnected cases |
| No invented case, number or outcome, in text or in motion; the link to the source is in the Excel | illustrative "cases" |
| Each opening case says what the report found and which lesson-plan section it belongs to | cases without a link to the topic |
| Every numbered lesson-plan item has its own teaching slide | items only mentioned in a list |
| Up to 60 words per slide and a "Remember" line for revision (DSP only; other courses keep the house limit) | 36 words, headline and animation alone |
| No Stop and Try, quiz, Predict, activity, assessment or break | the older slide style |
| The lecturer manages the time. Lecture length and minutes are not discussed | timing warnings, advice to trim |
| Add what a subtopic needs; only the lecturer drops slides | cutting to fit |
| Animations are interesting **and** informative | scenes in which cards open and labels appear |
| One workbook, `storyboard.xlsx` | versions side by side |

## 1. Order of the lecture

1. `cover`
2. `roadmap`: 3 to 8 topics. Group the lesson-plan subtopics; they need not match one to one.
3. `why`: 2 to 7 slides that answer "Why should I learn this?", directly after the road map and before the first topic.
4. For every topic: `outline` first, then its concepts.
5. Optional `recap` (the lecturer dropped it in Part 4), then `close`: one takeaway or open problem. Never "Questions?" or "Thank you".

### The why slides
- **The first one is the section itself**: headline "Why should I learn <topic>?", with the answer in plain words and one picture. Before writing, answer the question yourself in one sentence; every case must prove that sentence.
- **No invented case (the lecturer calls it a serious offence).** Every `why` case is a real event with a report, paper or official page that the manager opened and read. Its URL and page go into `evidence`. No such
  source: drop the case. Prefer the investigation report to a newspaper, and recorded values to a drawn curve. A schematic picture carries the label "Schematic" or "Illustration".
- **Each opening case ends with a remark** that names the reported problem and the lesson-plan section: "Report: spikes. Missing: outlier rejection (4.2, 4.4)." Write "Weak step" when a check existed and failed. Name the step only as far as the source says it; otherwise `check_note` says that the name is ours.
- Then a real case with a measured gain, the objection, and a limit. The slides form one argument: each ends with the question that the next one answers. A case in which the technique itself does nothing
  visible does not belong here, however interesting (the lecturer rejected four such unconnected cases for Part 4).
- One real case per slide, never a grid of four cases. Say who uses it, for what, and what goes wrong without it.
- Every case carries the ID of a source in `evidence`. Prefer standards, manufacturer documentation, and recent papers or field reports.
- One of them takes the strongest objection seriously, for example "Does AI make this unnecessary?", and answers it honestly, with the
  limits of the technique.
- Show the problem happening. A list of benefits is not a motivation.

### A reason for every subtopic
Besides the general opening, every numbered lesson-plan item has a **unique motivation**. `check` tests that it exists and has its own source.
- One `why` slide per item, inside its topic, before the first picture or definition of the item. Its first `plan_refs` entry is the item. No `remember`.
- Headline: "Why learn <subtopic>? <what happened>", for example "Why learn baseline subtraction? A moving ECG line can change a diagnosis."
- Text: what happened, the number, then one line that answers the question. Vary this line; the headline already asks, so "Learn it because ..." on every slide is tiring.
- The reason must need exactly this subtopic. "Data must be clean" fits every item and is therefore no reason.
- **Sources, in this order:** accident or industry report; academic study; documented standard practice (guideline, regulation, official procedure). Each source is the reason for one item only.
- `check_note` says what was not read (abstract only, summary page) and which part of the link to the subtopic is ours. Undated pages get the year "undated".
- No source found: leave the slide out, put the item number into `no_source` in `draft.json` (`["4.2.7"]`) and tell the lecturer. Do not fill it with an example.
- The analogy stays and follows the reason. Add one where the idea of the item has no picture yet.

### The animation is part of the claim
The review of Part 4 found nine slides whose text was true and whose animation was not. Therefore, on every slide with a source:
- No rescue, recovery, repeated reading, perfect filter or second ranking that the source does not report. End on the finding or leave the end open.
- A remedy shown for teaching is a separate replay, called so in `talk`; the historical event stays visible.
- Keep apart: recorded and simulated values, a study average and one device, a rate and a count of zero, readings and stations, an estimate and an observation.
- Name period, place and condition when the number needs them ("1997 to 2012", "one hospital", "for one float type").
- One example that stays unchanged is no general rule: write "Here ..." in `remember`.
- Schematic pictures carry the label "Schematic".

### The teaching pattern of a concept
The lecturer's order, and the most important rule of this file: **first the animation, then the definition with some basic maths, then the signal.** A version without definitions was rejected.

| Order | Kind | What it does | Needed |
|---|---|---|---|
| 1 | `analogy` | An everyday scene, animated, that behaves like the concept. No time series, no formula yet | always, before definition and signal |
| 2 | `definition` | Says what the thing **is**, in one plain sentence, with its basic maths and a small number. See below | always, for every technical term |
| 3 | `signal` | The same behaviour in a real or simulated signal. Reuse the colours and roles of the analogy | when the concept acts on a signal |
| 4 | `method` | A second step of the maths or a procedure, when it does not fit the definition slide | when there is more to calculate |
| 5 | `before_after` | The record before and after the technique, on the same axes | when the technique changes the data |
| 6 | `limits` | When not to trust it, or two methods compared | at least once per topic |

Other kinds: `goal` (what we want against what the sensor gives), `apply` (a case or decision that uses the technique), `innovate` (use inside an AI, IoT or robotic system).

**No "Stop and Try", no "Predict:", no quiz or check slides.** The lecturer dropped that approach. A slider stays welcome where moving it shows a behaviour; the lecturer moves it. Questions to the class
belong in `talk`.

### The definition slide
It answers "What is it?" for a student who has never met the word. Example of the lecturer, after the animation of skewness: "Skewness reveals directional asymmetry in the amplitude histogram. Watch for
outliers and ensure enough samples before interpreting skew."
- **Meaning**: one sentence that says what the term is or tells us. "SNR compares signal power with noise power" is not enough: say what power is, what a high and a low value look like, and what they mean for the record.
- **Basic maths**: the equation in its simplest form, every symbol named on the slide or in the picture, then a worked line with small numbers a student can follow by head.
- **Reading it**: the unit, or what a high, low or zero value tells; or one caution.
- **The animation makes the equation**: the numbers in the picture move into their places in the formula, and the result lands back on the picture. A formula beside a decoration does not help.
- One term per slide; two only when they are a pair, such as minimum and maximum. If 60 words are not enough, continue on a `method` slide.
- Terms also go into `terms`, section 6. A term may not appear on an earlier content slide (the `why` slides, structure slides and concept `overview` are exempt).

### Does the slide help?
Before a row is finished, cover the headline: do the picture and its movement still explain the idea? Then cover the picture: do the words still say something a student can write down and use later? If either
answer is no, rewrite the row.

- `concept` is a short name that joins the slides of one idea, for example `hampel-filter`. Its analogy and signals share it.
- Closely related items share one analogy. Do not invent one for every bullet.
- An analogy must map part by part: name in `rationale` what each element stands for, and say in `talk` where the analogy breaks.
- `stage` is the lecturer's framework: Understand, Explore, Apply, Evaluate, Innovate. A lecture moves through all five.

## 2. What a slide may hold

- One idea. The headline is a full sentence that states it (a question is fine for `why` and `apply`), at most 84 characters.
- `headline` + `text` + `labels` together: use the words the idea needs, usually 30 to 50, **never more than 60** (the lecturer raised this from 36 on 2026-12-30). Too long means two slides, not smaller text.
- Use added words for the reason, the origin of a number or its meaning in practice; never to repeat the headline. **Each sentence appears with the animation step it explains**, so no answer is on screen before the picture shows it.
- **`remember`: one revision line on every teaching slide** (not on cover, roadmap, outline, why, recap, close), at most 20 words, inside the 60. Students revise alone for the midterm and the exam, and an
  animation with only a headline does not help them. It is a statement that stands without the picture: the result and its reason, or when the method fails. It never repeats the headline. On an analogy it joins the
  scene to the concept and may name the term that comes next. It appears with the last step, in the same place on every slide. The sheet Revision collects these lines.
- At most 6 labels, each 1 to 6 words, placed on the thing they name.
- Everything the lecturer says goes into `talk`, not onto the slide.
- `cover`, `roadmap` and `outline` are exempt from the 60 words. A topic's take-home message has 1 to 3 points and at most 25 words.
- Numbers that are invented for teaching are named as such in `data`. Never present them as measured.

## 3. Animation

- **Reveal marks.** Each step says which line of `text` appears with it: `[Text 1]`, `[Text 2]`, each once and in order; `[Remember]` stands in the last step. A line that gives a result appears with the step that shows it, never earlier.

Write it so that somebody else can build it without asking.

- **Flat drawings, organic scenes (house rule H25).** Describe objects as flat 2D drawings, never 3D, shiny or metallic. Layout, viewpoint and way of telling differ from slide to slide; no pattern that repeats through the deck. Exception: a slide about a time series may be a plain running graph, and several may share that design.
- `visual`: what is on screen at rest, where it stands, the axes with units and ranges, and the values used.
- `animation`: one entry per → key press, in order. Each says what moves, from where to where, and what the students should notice.
  The first entry is the state on arrival. Usually 3 to 5 entries.
- Motion shows a process or reveals one step. A changing caption under a still picture is not an animation.
- **Things move as they do in reality (lecturer, 2026-12-30).** A bearing, shaft, fan or wheel rotates; a wave travels; a time series runs across the screen as if it is being recorded, with a moving point at its front; a spectrum grows or changes while the signal changes. A still image with words that appear is not accepted, also on `why`, `definition` and `method` slides.
  `visual` names what moves continuously and how (direction, speed, for example "shaft turns once in 2 s, slowed 50 times"); each `animation` step says what that motion does next. The object and its signal move together: one turn of the shaft draws one cycle. Slowed motion is labelled. For numbers and formulas, the numbers travel from the picture into their places.
  The motion may not invent an event: a schematic motion carries the label "Schematic". It pauses with Pause and has a still end state for reduced motion.
- **Interesting and informative (lecturer, 2026-12-30).** Interesting: something happens that students want to watch, with a turn or a surprise. Informative: the motion itself carries the idea, so that a student who saw it without words could say what changed and why. Decoration that moves is neither.
- Only `cover`, `roadmap` and `outline` may be plain reveals.
- `controls`: sliders with range and start value, or mode buttons. Leave it empty when nothing is gained. Pause and Replay need no mention.
- Everything must fit a phone by scrolling down only.
- Name the objects, colours, start and end positions, and values. "Reveal the comparison" cannot be built; the example below can.
- `format` describes what the scene really does; never choose it to satisfy the variety check. It is one code from `~/.claude/skills/slide-format-mix/SKILL.md` (D C S V G I H L P T M). Neighbours differ; the forms of
  one lecture vary. Analogies are usually `M`, and the lecturer's pattern allows more of them than that skill suggests.

### Example of the detail needed

> **headline** Two different birds look the same when you blink too slowly · **labels** 180 flaps/s, 20 flaps/s, Eyes open every 5 ms
>
> **visual** Two birds side by side on a pale sky, left an orange hummingbird, right a blue large bird. A dashed horizontal line joins
> their wing tips. Above them one eye. Below, a time axis from 0 to 50 ms with a tick every 5 ms.
>
> **animation**
> 1. The eye is closed and the scene is dark. Every 5 ms it opens for a flash; both wing tips stand at the same height each time. Students count: "same, same, same".
> 2. The eye stays open and time runs 100 times slower. The orange wing beats nine times while the blue one beats once.
> 3. Yellow dots stay where the flashes were. Both wing paths are drawn through the same dots: the fast path wiggles between them, the slow one passes smoothly.
> 4. The birds fade to 30 %, only the dots and the two paths remain. This picture returns as the signal on the next slide.
>
> **rationale** The eye stands for the sampler, the flash for one sample, the wing height for the amplitude. Without it, students meet
> aliasing as a formula and do not see why the information is lost. · **talk** ... "The analogy ends here: a bird has a body you recognise, a
> signal has only the dots."

## 4. Fields of a slide

| Field | Content |
|---|---|
| `id` | kebab-case, says what the slide is about, no position number, stable for ever. It becomes the slide address |
| `topic` | topic number; 0 for cover, road map, why, recap and close |
| `kind`, `concept`, `stage`, `format` | see above; `concept` may be empty for structural slides |
| `minutes` | a rough estimate of the speaking time, 1 to 3. For information only; the lecturer manages the time |
| `remember` | the revision line, section 2 |
| `headline`, `text`, `labels` | the exact words on screen; `text` and `labels` are lists. An `outline` has the topic name as headline |
| `visual`, `animation`, `controls` | section 3; `animation` is a list |
| `data` | where the shown data comes from: `synthetic: ...`, `illustration`, or an evidence ID or dataset with licence |
| `rationale` | why this slide exists at this place, and what the students would miss without it. One to three sentences |
| `talk` | list of 3 to 6 talking points: the opening line, what to point at, the likely misunderstanding, the bridge to the next slide |
| `plan_refs` | numbers from `storyboard.py plan`, for example `4.3.2`, `LO1`, `ACT`. **The first one is the item this slide teaches**; the others are touched. Every lesson-plan item must be the first one on a teaching slide. Naming an item in a list of faults does not teach it |
| `evidence` | IDs such as `E3`; required for `why` |

## 5. Changing the lesson plan

The lesson plan decides what is taught. The agent may propose changes, never make them silently. Each entry in `plan_changes` names the
item, the current text, the proposal, the reason, and evidence when it rests on practice. Types: `add`, `remove`, `merge`, `move`,
`correct`. Good reasons: an error, overlap with another part, outdated practice, a gap students need. Time is no reason. An item that
the storyboard does not teach must have such an entry.

## 6. JSON

```json
{
  "part": "part4_signal_preprocessing",
  "title": "Signal Preprocessing and Data Quality",
  "relevance": {"verdict": "Relevant", "why": "...", "against": "..."},
  "topics": [{"n": 1, "name": "...", "take_home": ["..."], "covers": ["4.1", "4.2"]}],
  "slides": [{"id": "", "topic": 0, "kind": "", "concept": "", "stage": "", "format": "", "minutes": 1.5,
              "headline": "", "text": [], "labels": [], "visual": "", "animation": [], "controls": "", "data": "",
              "rationale": "", "talk": [], "plan_refs": [], "evidence": []}],
  "terms": [{"term": "median", "meaning": "", "maths": "", "example": "", "slide": "id of its definition slide"}],
  "plan_changes": [{"type": "merge", "item": "4.3.4", "current": "", "proposed": "", "reason": "", "evidence": []}]
}
```

`evidence.json` is a list of:

```json
{"id": "E1", "claim": "one sentence the source really supports", "role": "for | limit", "who": "company, body or authors",
 "source": "title", "year": 2025, "type": "investigation report | standard | regulation | official page | manufacturer | paper | field report | other", "url": "",
 "quote": "at most 25 words copied from the source", "slide_idea": "for which lesson-plan item, and how it could look",
 "checked": "", "check_note": ""}
```

Only the manager fills `checked` and `check_note`.
