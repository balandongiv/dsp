# How to use the lecture storyboard skill

The skill turns the `lesson_plan.md` of one part into **one Excel file** with one row per slide. You edit the Excel first. The HTML slides are built only after you approve it.

Open Claude Code in the `dsp` folder and write a normal sentence. To be sure the skill is used, start with `/lecture-storyboard`.

**The steps:** start a part → edit the Excel → ask Claude to apply your edits → (optional) Astra's review → approve → build the slides.

---

## 1. Start a new part

Short version:

```
/lecture-storyboard Make the storyboard for Part 5 (time series feature).
```

With your own wishes (delete the lines you do not need):

```
/lecture-storyboard Make the storyboard for Part 5 (time series feature).
Also use: <file or folder with your notes>
Must include: <example or topic you want>
Leave out: <what another part already covers>
```

The part needs a `lesson_plan.md` in its folder. All 14 parts have one.

Claude finds and checks the sources, writes the draft and prepares the Excel.

## 2. Edit the Excel

File: `slides/<part folder>/storyboard/storyboard.xlsx`, sheet **Storyboard**.

Set the **Status** of each row:

| Status | Meaning |
|---|---|
| Draft | Not decided yet |
| Approved | Keep it exactly as it is |
| Change | Write what you want in **Your comment** |
| Drop | Remove the slide |

- You can also type directly into the cells.
- You can insert rows or move whole rows. Leave the ID of a new row empty.
- **Save and close the file when you finish.** Claude cannot update it while it is open in Excel.

The other sheets:

| Sheet | What it shows |
|---|---|
| Overview | How to edit, topics, take-home messages |
| Revision | The "Remember" lines for the students |
| Evidence | Every source, its link and quote, and what was checked |
| Definitions | Each term with its meaning, maths and example |
| Review | The reviewer's remarks and Claude's decisions |
| Plan changes | Suggested changes to the lesson plan: Accept or Reject |
| Coverage | For each subtopic: why learn it, source, analogy, slides |

## 3. Apply your edits

```
/lecture-storyboard I have edited the Part 4 Excel. Read it and revise.
```

Approved rows stay unchanged. Repeat steps 2 and 3 until you are happy.

## 4. Ask Astra for a review (optional)

```
/lecture-storyboard Ask Astra to review the Part 4 storyboard and give feedback.
```

Astra is expensive, so it runs only when you ask. Do not edit the Excel until the review is finished. Claude then tells you which remarks it accepts or declines, and why.

## 5. Build the HTML slides

When every row is Approved or Drop:

```
The Part 4 storyboard is approved. Build the HTML slides from it.
```

To judge the style first:

```
Build only these slides from the Part 4 storyboard as a trial: <slide titles>
```

This step uses the slide builder, not the storyboard skill.

---

## Other useful prompts

Use the slide **title**, not its number. Numbers move when slides are added or dropped.

**Find a better example**

```
/lecture-storyboard In Part 4, find another real case for the slide "Why learn the Hampel filter?"
```

**Improve an animation**

```
/lecture-storyboard Improve the animation of the slide "Why learn SNR?" in Part 4.
```

**Add an analogy**

```
/lecture-storyboard Add an analogy for <subtopic> in Part 4.
```

**Add a subtopic**

```
/lecture-storyboard Add <subtopic> to Part 4, in the lesson plan and in the storyboard.
```

**Check the sources**

```
/lecture-storyboard Check all quotes and links in the Part 4 storyboard.
```

**Check that all topics are covered**

```
/lecture-storyboard Is every subtopic of the Part 4 lesson plan taught in the storyboard?
```

**Continue after a limit or a closed session**

```
/lecture-storyboard Continue the unfinished storyboard work.
```

**Change a rule for all later parts**

```
Update the lecture-storyboard skill: <your new rule>
```

---

## What the skill already knows

You do not need to repeat these in a prompt:

- **Order for each subtopic:** why learn it, animated analogy, definition with basic maths, then the signal where it applies.
- **Opening:** a section "Why should I learn <topic>?" with real cases.
- **Motivation:** every subtopic has its own reason and its own source. Industry reports first, then academic studies or standard practice.
- **No invented cases, numbers or results,** also not in the animations. If no source is found, Claude tells you.
- **Text:** up to 60 words per slide, with a "Remember" line for revision on the teaching slides.
- **No** Stop and Try, quiz, activity or assessment.
- **You manage the time,** and only you drop slides.
- **One Excel file.** Older ones are kept in `storyboard/_work/old_workbooks/`.

The full rules are in `.claude/skills/lecture-storyboard/references/storyboard-rules.md`.

---

## Part names

| Part | Topic | Part | Topic |
|---|---|---|---|
| 1 | Introduction | 8 | Kalman filter |
| 2 | Sampling and aliasing | 9 | Adaptive signal processing |
| 3 | Image digitalisation | 10 | Correlation and event detection |
| 4 | Signal preprocessing | 11 | Wavelet |
| 5 | Time series feature | 12 | Sensor fusion |
| 6 | Frequency domain analysis | 13 | Signal classification |
| 7 | FIR digital filtering | 14 | Time series forecasting |
