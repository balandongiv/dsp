# Storyboard brief: <PART>

**Goal.** Draft the complete storyboard of "<TITLE>": every slide with wording, visual, animation, rationale and talking points.

**Read first, in full**
1. `.claude/skills/lecture-storyboard/references/storyboard-rules.md`: binding, with the JSON format
2. `C:/Users/balan/.claude/rule/slide_design_rule/00_house_hard_rules.md`
3. `teaching_philoshphy_dsp.md`
4. `slides/<PART>/lesson_plan.md`, and its numbered items: `<PYTHON> .claude/skills/lecture-storyboard/scripts/storyboard.py plan <PART>`
5. `slides/<PART>/storyboard/evidence.json`: use only entries with `checked` `yes` or `partly`, and claim no more than `check_note` allows

**Examples the lecturer likes, for the teaching idea only** (they hold too many words for the present rules):
- why: `slides/part2_sampling_and_aliasing/slides/sld2_sampling_aliasing_3e37.html`, `slides/part7_fir_digital_filtering/slides/sld2_fir_filtering_e7fd.html`
- analogy: `slides/part2_sampling_and_aliasing/slides/sld3_blinking_eye_bird_104e.html`
- what we want against what the sensor feels: `slides/part2_sampling_and_aliasing/slides/sld4_motor_housing_vibration_dcf1.html`

**Also use:** <OTHER INPUT FILES OR "nothing else">

**Manager's decisions for this part:** <VERDICT, CASES FOR THE WHY SLIDES, SCOPE LIMITS, LINKS TO OTHER PARTS>

**Write only:** `slides/<PART>/storyboard/draft.json`. A helper script that produces it goes in `slides/<PART>/storyboard/_work/`.

**How to work.** Write one topic at a time and reread it before the next. Every field is written for its own slide: no default texts and no
loops that fill fields. The script catches some filler, but the manager reads every row. Use a script only for numbers and for joining the topics.

**Reasons.** Every numbered lesson-plan item gets its own `why` slide from `evidence.json`, before its analogy or definition, and its own teaching slide. Text, picture and animation show only what the
source reports: read "The animation is part of the claim" in the rules. No source for an item: leave the slide out and list the item at the end.

**Time.** `minutes` is a rough estimate per slide. Do not fit the draft to a total, and do not leave anything out to save time.

**Done when** `<PYTHON> .claude/skills/lecture-storyboard/scripts/storyboard.py check <PART>` reports 0 errors, and you have considered every warning.
Do not shorten a talking point or rationale to a stub to finish sooner. Recalculate every number. Do not commit or edit other files.
Finish with: slide count, remaining warnings with the reason, items without a source, and the three slides you are least sure about.
