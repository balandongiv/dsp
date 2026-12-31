# Evidence brief: <PART>

**Goal.** Find out whether "<TITLE>" is still relevant in industry and research, and collect
(a) cases for the opening slides "Why should I learn this?" and (b) **one different case for every numbered lesson-plan item**, as the reason to learn it.
List the items with `<PYTHON> .claude/skills/lecture-storyboard/scripts/storyboard.py plan <PART>`.

**Read:** `slides/<PART>/lesson_plan.md`, `teaching_philoshphy_dsp.md`, sections 1 and 6 of
`.claude/skills/lecture-storyboard/references/storyboard-rules.md`, and: <OTHER INPUT FILES OR "nothing else">.

**Write only:** `slides/<PART>/storyboard/evidence.json` (list format in section 6, `checked` and `check_note` left empty).

**Do**
- Search the web and open the pages. 5 to 8 entries for the opening, mostly from <YEAR-4> to <YEAR>, and one per item. A documented accident, discovery or standard in force may be older.
- Cover at least three fields among: machines, energy, medical and wearable devices, robotics and vehicles, IoT and environment, consumer
  electronics, AI pipelines.
- At least two entries with `role: "limit"`: evidence that the topic matters less than claimed, is being automated, or can do harm.
- At least two concrete cases where something went wrong or was measurably improved, with numbers when the source gives them.
- Look for at least one well-known incident, and check whether the popular version of the story is a myth.
- For an item look in this order: accident or industry report, academic study, documented standard practice (guideline, regulation, official procedure). The case must need exactly this item. Put its number in `slide_idea`.
- Give the number, period, place and condition of each result, and say when only the abstract was open.
- Prefer the original document to an article about it. Use pages that open without a login.

**Do not** cite a page you did not open, guess a URL, or turn "may" into "does". No source for an item: say so, never invent a case (the lecturer calls it a serious offence).
Do not commit or edit other files.

**Done when** the file is valid JSON, every URL was opened, and every quote stands word for word in its source. Work in groups of about ten items and save after each. Finish with: is the
topic relevant, the strongest case, the strongest objection, and the items without a source.
