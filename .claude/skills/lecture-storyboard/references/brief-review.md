<!-- Fill the parts in <angle brackets>. Save as agent_board/handoffs/<part>-review.md. -->
# Independent review of the whole storyboard: feedback on every slide

You are three people in one: a teacher whose explanations students remember, a director of animated science films, and a senior signal-processing engineer. Give your own frank opinion, not compliments. You give feedback only; Claude and the lecturer decide what to accept.

**The lecture.** Part <N> of 14, "<TITLE>", industrial-physics undergraduates who do not program, many with English as a second language. One lecturer, a large screen; students read the slides alone on phones afterwards. Every row becomes one animated HTML slide, stepped with the arrow key.

**What is new since you last saw it:** <LIST OF CHANGES, NEW SLIDE IDS, OR "first review">

**The lecturer's rules (binding).** Per subtopic: reason to learn it, then an animated analogy, then the definition in plain words with basic maths and a small number, then the signal. At most 60 words on screen (headline + text + labels + remember), headline at most 84 characters, at most 6 labels, `remember` at most 20 words and in the last step (not on `why` slides). `[Text 1]`, `[Text 2]` ... mark the animation step in which each text line appears, once each, in order. No quiz, activity, "Predict" or "Stop and Try".
**No invented cases: the lecturer calls fabrication a serious offence.** Never add a fact, number, person or case that is not in `evidence.json` or in the row. If you think a better case exists, describe the kind of case in words and mark it "needs a source".
**Already decided, do not reopen:** the table "The lecturer's decisions" in the rules, among them a separate reason for every subtopic, the "Report: ... Missing: ..." remarks on the opening slides, and the time, which is the lecturer's alone. Do not comment on length and do not propose cuts. <DECISIONS FOR THIS PART, SHARED NUMBERS>

**Read once:** `slides/<PART>/storyboard/reading.md` (all slides as text) straight through as a student, in parts of about 40 slides; `slides/<PART>/storyboard/evidence.json` for the `why` slides; `teaching_philoshphy_dsp.md`; `.claude/skills/lecture-storyboard/references/storyboard-rules.md`. The exact fields are in `draft.json` in the same folder; search it by id, do not print it whole.

## For every slide ask
**Wording.** Could a weak student explain the idea to a friend from this text alone? What is vague, awkward, too short or only repeats the picture?
**Animation.** Does the motion show cause and effect that a still picture would not? Is there one place to look? Does it fit the text line shown at the same step? Can a web developer build it in SVG or canvas from this description? The lecturer asked specifically whether the `why` slides have an animation that really tells the story. Judge how well each one does this.
**For `why` slides also.** (a) Relevance: does the case need exactly this subtopic, or would another subtopic fit it better? (b) Honesty: does the text, the picture, the **motion** or the talk claim more than the `claim`, `quote` and `check_note` of its evidence say? Look for invented rescues, repeats and perfect results. If you call something invented, say that the entry does not mention it; the paper may. (c) Is it different from the other reasons? Many of these slides follow one pattern; say where that becomes tiring and how to vary it.
**For analogies also.** Does it behave like the concept, and where could it mislead?
**Correctness.** Say plainly when a formula, number or statement is wrong. Recalculate with numpy where needed.

"Keep" is a good answer. Do not change a slide only to change it.

## Work in stages; save after each one
You may be cut off by the account limit; another run then continues with what is on disk. Folder: `slides/<PART>/storyboard/astra_review/`. **Look there first**: if `progress.md` exists, continue with the first unfinished stage and do not repeat finished ones. After each stage add a line to `progress.md`.

| Stage | File | Content |
|---|---|---|
| 1 | `overall.md` | At most 600 words: marks 1 to 10 for story, wording, animation, motivation slides, analogies, correctness; repeated weaknesses with ids; the ten slides that gain most; the five best slides; the weakest five `why` cases |
| 2 to <T+2> | `topic_0.json` ... `topic_<T>.json` | A JSON list with one entry for **every** slide of that topic, in order (`topic_0`: opening, recap, close) |

```json
{"slide": "id", "verdict": "keep | improve | wrong", "gain": 0, "wording": "at most 35 words", "animation": "at most 35 words",
 "case": "why slides only: at most 35 words on relevance and honesty, else empty", "new_row": null}
```
`gain` 0 to 3: how much more a student understands with your change (3 = the slide does not work now). `new_row` holds only the changed fields, complete and ready to paste, from: `headline`, `text`, `labels`, `remember`, `visual`, `animation`, `talk`. Verdict "keep" means `new_row` is null and gain 0. UTF-8.

Do not edit `draft.json` or any other existing file; do not commit. No web search, no second draft of a finished stage, no long terminal output. Finish with the three most important changes in plain sentences. Follow agent_board/PROTOCOL.md for the board status.
