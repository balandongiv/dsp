---
name: lecture-storyboard
description: Turn the lesson_plan.md of one DSP part into one editable Excel storyboard (one row per slide - wording, visual, animation steps, rationale, talking points, source links) before any HTML slide is built. Every subtopic gets its own documented "Why learn X?" slide, an animated analogy, a definition with basic maths and a signal. Claude manages and checks, Codex researches and drafts; the finished storyboard goes directly to the HTML build. Use when the user asks for a storyboard, slide framework or slide draft for a part, motivation or "why" slides, a review of a storyboard, or wants an edited storyboard revised or handed to the slide builder. Also holds the brief, minimum level and check for drawing animated picture scenes with any LLM provider (Gemini, ChatGPT Sol, Claude). Do not use to restyle finished HTML decks (use teaching-builder-ppt).
---

# Lecture storyboard

Input: `slides/<part>/lesson_plan.md`. Output: **one** workbook, `slides/<part>/storyboard/storyboard.xlsx`, which the lecturer edits. No HTML is made here.

Read `references/storyboard-rules.md` first: the lecturer's decisions, the teaching pattern and the meaning of every field. Codex and Astra read it too.
`SB` = `python .claude/skills/lecture-storyboard/scripts/storyboard.py`, run from the repository root. Python needs openpyxl (here `C:/Users/balan/anaconda3/python.exe`).

## Who decides what

| Who | What |
|---|---|
| Lecturer | Content, wording, order, **time**, what is dropped, approval, changes to the lesson plan |
| Claude | Briefs, opening the sources, judging the draft, the scripts, accepting or declining review remarks, talking to the lecturer |
| Codex | Research and drafts: facts, wording, order, numbers. One worker at a time |
| Astra | No step in the storyboard (lecturer, 2026-12-30: "directly create the HTML slide from the storyboard, this is more efficient"). Only when the lecturer asks for it by name |

Draft and report; do not question the lecturer's decisions. Never raise the total time and never advise to trim or drop. Correct an error of fact without waiting, and say so.

## New storyboard

1. **Look.** Read the lesson plan and list what is in the part folder: research files, `.docx` reports and an existing deck are inputs. `SB plan <part>` lists the numbered items (`4.3.2`, `LO1`).
2. **Evidence.** Fill `references/brief-evidence.md` and launch Codex. It needs cases for the opening **and one different case for every numbered item**. It writes `storyboard/evidence.json`.
3. **Check every source.** `python .claude/skills/lecture-storyboard/scripts/sources.py fetch <part>` downloads the pages; `... quotes <part>` tests each quote word for word.
   A page that is gone (404) gets the link of the archive copy you read. For a robot check or a scan, save the text by hand as `_work/sources/<ID>.txt`.
   Then read the passage yourself and set `checked` (`yes`, `partly`, `no`) and `check_note`: what you did not read, and what is our own link to the subtopic. Correct a claim that says more than its source.
   A search extract is not a source. An entry with `no` may not appear on a slide. Judge the relevance of the topic honestly, with the best case against it.
4. **Terms.** List every technical word in `storyboard/terms.json` (`term`, `words` that show it). `check` then demands a definition slide for each, after an animation and before the word is used.
5. **Draft.** Fill `references/brief-draft.md` and launch Codex. It writes `storyboard/draft.json`.
6. **Check.** `SB check <part>`. Errors go back to Codex once, quoted. Then read every row, because the script cannot judge these:
   - Does the `why` case need exactly this subtopic? Does text, picture or **animation** show more than the source reports?
   - Does the analogy behave like the concept, and is it said where it stops being true?
   - Could an animator build the scene from the row alone? Does the motion show the cause?
   - Is every number, formula and unit right? Recalculate.
   - Is each lesson-plan item really taught, not only named? Sheet Coverage shows it.
7. **Build the workbook** as described below, and report.
8. **HTML directly from the storyboard**, see "From the storyboard to HTML". No review round in between.

Pilot one part before running several.

## The Excel workbook

`SB build <part>` writes `storyboard.xlsx` when `check` has no errors. There is never a second version beside it: the file before goes to `_work/old_workbooks/` with its date.

| Sheet | Holds |
|---|---|
| Overview | relevance, how to edit, topics with take-home messages and minutes |
| Storyboard | one row per slide. Yellow = words on screen. Status, comment, animation steps, talking points, source link, lesson-plan topics by name |
| Revision | the "Remember" lines for the students, linked to the storyboard |
| Evidence | claim, quote, link, what was checked, where used |
| Definitions | each term with meaning, maths and example |
| Review | every reviewer remark with Claude's decision and reason |
| Plan changes | proposals for the lesson plan, Accept or Reject |
| Coverage | per lesson-plan item: reason to learn it, its source, analogy, slides |

After each build:
1. `SB text <part>` refreshes `reading.md`.
2. `SB read <part>`, then compare `edited.json` with `draft.json`: no field may differ. Delete `edited.json` afterwards; it is only for the lecturer's edits.
3. Say in the report what changed since the last file. Slide numbers move when a row is added or dropped, so name slides by title too.

**The lecturer's edits come first.** `build` stops when the workbook was changed after the last build and not read yet, or is open in Excel. Then run `SB read <part>` and continue from `edited.json`. Never work around this.

## After the lecturer edited the file

- `SB read <part>` writes `edited.json`. The workbook is now the source of truth; never go back to the old `draft.json`.
- **Approved** rows stay exactly as they are. **Change** rows follow the comment. **Drop** rows are removed; nothing else is dropped.
- Few changes: make them yourself. Many: give Codex only the `Change` rows with their comments. The new `draft.json` starts from `edited.json`.
- `SB check <part> --against edited.json` fails if an `Approved` row changed. Then build.
- **Lesson plan:** apply only rows marked `Accept` on "Plan changes", and only when the lecturer asks.
- **Hand over:** when all rows are `Approved` or `Drop`, give `edited.json` to `teaching-builder-ppt`. The wording is the lecturer's (H18); the builder does not rewrite it.
- **Folder of the finished deck:** `index.html`, `css`, `js`, `slides`, `shared` lie directly in `slides/<part>/`, as in `part1_introduction`, never in `html/<part>/`. Only briefs, picture sources and tools stand in `slides/<part>/html/`; they are working files. When the deck is finished, tell the lecturer what they hold and delete them when asked, not before.

## From the storyboard to HTML

The lecturer decided on 2026-12-30: no separate checking or animation round by Astra; build the HTML slides directly from the storyboard.
- `SB read <part>` first: the lecturer's edits in the workbook count. `Drop` rows are not built, `Change` rows are settled first.
- `teaching-builder-ppt` builds from `edited.json` (or `draft.json` when nothing was edited). Words, numbers, order and sources come from the storyboard; the animation may be improved while it is built, because there it can be seen.
- `references/brief-animation.md`, section "How things move", and `references/astra-prompting.md` hold for whoever builds: real physics, cause before effect, one place to look.
- Judge the motion in the running slide, from frames taken during the movement, not from its description: does anything slide, jump or appear without a cause?
- **Picture slides (why, analogy, machines, people):** follow `references/scene-quality.md`. Every provider gets the same brief (`scripts/scene.py brief`), must pass `scene.py check`, and is compared with `assets/scene_reference/reference.png`. The Gemini Helium slides there are the minimum level (lecturer, 2026-12-30).
- Build one topic first and show it to the lecturer, then the rest.

## Review by Astra (only when the lecturer asks)

`gpt-6.3-astra` at `low`. It is expensive and may be cut off, so the brief works in stages that are saved one by one.
1. Finish first: one built workbook with all changes, `SB text <part>`. Ask the lecturer not to edit until the review is in.
2. Fill `references/brief-review.md`. Astra writes to `storyboard/astra_review/` and never touches `draft.json`.
3. Judge each remark against the source and the rules. Astra is often right about overclaiming and sometimes wrong: in Part 4 it called a result invented that the paper does report, and it removed remarks the lecturer had asked for.
4. Write `storyboard/astra_review/decisions.json`: `{"slide-id": {"decision": "Rejected", "reason": "...", "fields": {}}}` only for slides where you do **not** take the proposal as it is. `fields` holds your own replacement.
5. `python .claude/skills/lecture-storyboard/scripts/merge_review.py <part>` applies the rest, keeps a backup and fills the sheet Review. Then check and build.
6. Tell the lecturer: the marks, what was wrong in plain words, what you accepted, what you declined and why.

## Workers

- Start every worker with `scripts/run_codex.ps1 <agent> <handoff file name>.md <level> -Model <model>` as a background task. The handoff is a bare file name in `agent_board/handoffs/`, not a path.
- Model and level come from `~/.claude/routing/providers.json`; `terra`/`medium` suits research, `sol`/`medium` the draft (`terra` filled animations with set phrases).
- **Logins:** the script takes the Team login with the most room and moves to the other one at a limit (`$HOME/.claude/routing/codex_accounts.json`). The personal login only when the lecturer said so for this work: `-AllowLogin cisir4 -Authorization "<their words>"`. Exit code 75: no credit left, ask the lecturer.
- **Which login has room, and when a full one returns:** skill `codex-account-monitor`. "Out of credits" often means only that the 5-hour window is full.
- **Cut off:** `agent_board/pending/<agent>.json` exists while a worker is unfinished, with the command to start it again. Look there at the start of a session and check what is on disk first.
- One refused shell command at the start is normal in the sandbox; look whether the log keeps growing before stopping a worker.
