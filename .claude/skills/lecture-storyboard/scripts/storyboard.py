"""Check a lecture storyboard and move it between JSON and Excel.

  storyboard.py plan  <part>                     list the lesson-plan items with their numbers
  storyboard.py check <part> [--against FILE]    test storyboard/draft.json against the rules
  storyboard.py text  <part>                     draft.json -> storyboard/reading.md, short copy for reviewers
  storyboard.py build <part>                     write storyboard/storyboard.xlsx; the one before goes to _work/old_workbooks/
  storyboard.py read  <part> [--xlsx FILE]       storyboard.xlsx -> storyboard/edited.json

<part> is a folder name under slides/, or its start when only one folder matches ("part4").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

SLIDES = Path(__file__).resolve().parents[4] / "slides"
MAX_WORDS, MAX_HEADLINE, MAX_LABELS, MAX_TAKE_HOME, MAX_REMEMBER = 60, 84, 6, 25, 20
KINDS = ["cover", "roadmap", "why", "outline", "analogy", "definition", "goal", "signal", "method", "before_after",
         "limits", "apply", "innovate", "recap", "close"]
OLD_STYLE = re.compile(r"stop\s*(&|and)\s*try|\bpredict\s*:|\bquiz\b|\bcheck \d", re.I)  # the lecturer no longer teaches this way
STRUCTURAL = {"cover", "roadmap", "outline"}  # exempt from the word limit and the content fields
NO_REMEMBER = STRUCTURAL | {"why", "recap", "close"}  # every other slide ends with a revision line
STAGES = ["Understand", "Explore", "Apply", "Evaluate", "Innovate"]
FORMATS = list("DCSVGIHLPTM")
CODE_FORMATS = set("DCPT")  # students of this course do not program
STATUSES = ["Draft", "Approved", "Change", "Drop"]

COMPUTED = ("no", "words", "sources", "plan_names")  # written into the workbook, not read back
# Storyboard sheet: (field, heading, width, is_list). "no" and "words" are formulas.
COLUMNS = [
    ("no", "No.", 5, False), ("status", "Status", 11, False), ("comment", "Your comment", 28, False),
    ("kind", "Slide kind", 12, False), ("headline", "Headline (on screen)", 32, False),
    ("text", "Text (on screen)", 30, True), ("labels", "Labels on the picture (on screen)", 26, True),
    ("remember", "Remember (on screen, last step)", 34, False),
    ("words", "Words", 7, False), ("visual", "What is on screen", 46, False),
    ("animation", "Animation, one line per → key", 56, True), ("controls", "Controls", 24, False),
    ("rationale", "Why this slide", 40, False), ("talk", "Talking points", 56, True),
    ("minutes", "Min", 6, False), ("topic", "Topic", 7, False), ("stage", "Framework", 12, False),
    ("format", "Format", 8, False), ("concept", "Concept", 18, False), ("data", "Data source", 24, False),
    ("plan_refs", "Lesson plan", 13, True), ("plan_names", "Lesson-plan topics (first = main one)", 46, False), ("evidence", "Evidence", 10, True),
    ("sources", "Source report (link)", 48, False), ("id", "Slide ID (keep)", 24, False),
]
HEADER_ROW = 1
CHANGE_COLUMNS = [("decision", "Decision", 12), ("type", "Type", 10), ("item", "Item", 9), ("current", "Now", 40),
                  ("proposed", "Proposed", 48), ("reason", "Reason", 56), ("evidence", "Evidence", 10)]


# ---------- input ----------

def part_folder(name: str) -> Path:
    exact = SLIDES / Path(name).name
    if exact.is_dir():
        return exact
    hits = [p for p in SLIDES.iterdir() if p.is_dir() and re.match(re.escape(name) + r"(?!\d)", p.name)]
    if len(hits) != 1:
        sys.exit(f"'{name}' matches {len(hits)} folders in {SLIDES}: {[p.name for p in hits]}")
    return hits[0]


def load(path: Path):
    if not path.exists():
        sys.exit(f"Missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def lesson_plan(folder: Path) -> tuple[dict[str, str], int]:
    """Numbered items of the lesson plan, and its minutes without breaks."""
    items: dict[str, str] = {}
    section, subtopic, count, minutes = "", "", 0, 0
    scope = folder / "storyboard" / "scope.md"  # same format; used when the lecturer asks for more inputs than the lesson plan
    for raw in (scope if scope.exists() else folder / "lesson_plan.md").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("### "):
            section, subtopic = line.strip("#* ").lower(), ""
        elif "outcome" in section and (m := re.match(r"(\d+)\.\s+(.*)", line)):
            items[f"LO{m[1]}"] = m[2]
        elif m := re.match(r"\*\*(\d+\.\d+)\s+(.*?)\*\*", line):
            subtopic, count = m[1], 0
            items[subtopic] = m[2]
        elif subtopic and (m := re.match(r"[-*]\s+(.*)", line)):
            count += 1
            items[f"{subtopic}.{count}"] = m[1]
        elif (m := re.match(r"\|\s*(\d+)\s*min\s*\|\s*(.*?)\s*\|", line)) and "break" not in m[2].lower():
            minutes += int(m[1])
            if "activity" in m[2].lower():  # taught only when the timetable gives it time
                items["ACT"] = m[2]
    return items, minutes


# ---------- check ----------

def word_count(slide: dict) -> int:
    return len(" ".join([slide["headline"], *slide["text"], *slide["labels"], slide.get("remember", "")]).split())


def check(board: dict, evidence: list[dict], items: dict[str, str], minutes: int,
          previous: dict | None = None, required_terms: list[dict] | None = None) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    slides = [s for s in board["slides"] if s.get("status") != "Drop"]
    sources = {e["id"]: e for e in evidence}
    kinds = [s["kind"] for s in slides]

    for s in slides:
        _check_slide(s, sources, items, errors, warnings)
    ids = [s["id"] for s in slides]
    errors += [f"{i}: id used twice" for i in sorted({i for i in ids if ids.count(i) > 1})]

    # Order of the lecture
    if kinds[:2] != ["cover", "roadmap"]:
        errors.append("slides 1 and 2 must be cover and roadmap")
    lead = 0
    while kinds[2 + lead:3 + lead] == ["why"]:
        lead += 1
    if not 2 <= lead <= 7:
        errors.append(f"{lead} why slides directly after the road map; needed: 2 to 7")
    if kinds[-1:] != ["close"]:  # a recap is optional: the lecturer dropped it in Part 4
        errors.append("the lecture must end with a close slide")

    # Filler: the same sentence on many slides, one length for all
    for field in ("animation", "rationale", "talk", "visual"):
        lines = [x for s in slides for x in ([s[field]] if isinstance(s[field], str) else s[field]) if x]
        for line in sorted({x for x in lines if lines.count(x) > 2}):
            errors.append(f"{field} text repeated on {lines.count(line)} slides: '{line[:70]}'")
    lengths = [float(s["minutes"]) for s in slides]
    if max(lengths.count(x) for x in lengths) > 0.6 * len(lengths):
        warnings.append("most slides have the same minutes; estimate each from its talking points")

    _check_topics(board["topics"], slides, errors, warnings)
    _check_flow(slides, errors, warnings)
    _check_terms(board.get("terms", []), required_terms or [], slides, errors)

    # Lesson plan
    used = {r for s in slides for r in s["plan_refs"]}
    argued = {str(c["item"]) for c in board.get("plan_changes", [])}
    for key, text in items.items():
        is_group = any(k.startswith(key + ".") for k in items)
        if not is_group and key not in used and key not in argued and key.rpartition(".")[0] not in argued:
            errors.append(f"lesson plan {key} ({text}) is on no slide and has no proposed change")
        elif not is_group and "." in key and not any(s["plan_refs"][:1] == [key] and s["kind"] not in STRUCTURAL | {"why", "analogy", "recap", "close"} for s in slides):
            errors.append(f"lesson plan {key} ({text}) is only mentioned: no teaching slide has it as its main (first) item")
    # Every lesson-plan item has its own reason to learn it, right in its topic, with its own source
    opening = {s["id"] for s in slides[2:2 + lead] if not s["headline"].startswith("Why ")} | {slides[2]["id"]}
    reasons = [s for s in slides if s["kind"] == "why" and s["id"] not in opening]
    for key, text in items.items():
        if re.fullmatch(r"\d+\.\d+\.\d+", key) and not any(s["plan_refs"][:1] == [key] for s in reasons):
            told = key in board.get("no_source", [])  # nothing trustworthy found: an open point, not a reason to invent a case
            (warnings if told else errors).append(f"lesson plan {key} ({text}) has no 'Why learn ...?' slide of its own" + (": no source found" if told else ""))
    cited = [e for s in reasons for e in s["evidence"]]
    errors += [f"evidence {e} is the reason for {cited.count(e)} items; each item needs its own" for e in sorted(set(cited)) if cited.count(e) > 1]
    for missing in [x for x in STAGES if x not in {s["stage"] for s in slides}]:
        warnings.append(f"no slide at framework stage {missing}")

    if previous:
        now = {s["id"]: s for s in board["slides"]}
        for old in previous["slides"]:
            if old.get("status") != "Approved":
                continue
            new = now.get(old["id"])
            fields = [f for f, *_ in COLUMNS if f not in (*COMPUTED, "status", "comment")]
            changed = [f for f in fields if new and new.get(f) != old.get(f)]
            if new is None or changed:
                errors.append(f"{old['id']}: approved slide {'is missing' if new is None else 'changed: ' + ', '.join(changed)}")
    return errors, warnings


def _check_slide(s: dict, sources: dict, items: dict, errors: list, warnings: list) -> None:
    name, structural = s["id"] or "(no id)", s["kind"] in STRUCTURAL
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", s["id"]):
        errors.append(f"{name}: id is not kebab-case")
    if re.match(r"\d", s["id"]):
        errors.append(f"{name}: id starts with a number; positions change, ids do not")
    if s["kind"] not in KINDS:
        errors.append(f"{name}: unknown kind '{s['kind']}'")
    for field, allowed in (("stage", STAGES), ("format", FORMATS)):
        if s[field] not in allowed and not (structural and not s[field]):
            errors.append(f"{name}: unknown {field} '{s[field]}'")
    if not float(s["minutes"] or 0) > 0:
        errors.append(f"{name}: no minutes")
    needed = ["headline", "rationale", "talk"] + ([] if structural else ["visual", "animation", "data", "plan_refs"])
    errors += [f"{name}: {f} is empty" for f in needed if not s[f]]
    if not structural:
        words = word_count(s)
        if words > MAX_WORDS:
            errors.append(f"{name}: {words} words on screen, limit {MAX_WORDS}")
        if len(s["headline"]) > MAX_HEADLINE:
            errors.append(f"{name}: headline has {len(s['headline'])} characters, limit {MAX_HEADLINE}")
        if len(s["headline"].split()) < 4:
            errors.append(f"{name}: headline is not a full sentence")
        if len(s["labels"]) > MAX_LABELS:
            errors.append(f"{name}: {len(s['labels'])} labels, limit {MAX_LABELS}")
        _check_reveal(s, name, errors)
        if s["format"] in CODE_FORMATS:
            warnings.append(f"{name}: format {s['format']} is for code, prompts or terminals")
        if s["animation"] and sum(len(a.split()) for a in s["animation"]) / len(s["animation"]) < 12:
            errors.append(f"{name}: animation steps are too short to build from")
        if len(s["animation"]) == 1:
            warnings.append(f"{name}: only one animation step")
    errors += [f"{name}: unknown lesson-plan item {r}" for r in s["plan_refs"] if r not in items]
    if s["kind"] == "why" and not s["evidence"]:
        errors.append(f"{name}: why slide without evidence")
    for ref in s["evidence"]:
        if ref not in sources:
            errors.append(f"{name}: unknown evidence {ref}")
        elif sources[ref].get("checked") not in ("yes", "partly"):
            errors.append(f"{name}: evidence {ref} was not confirmed by the manager")


def _check_reveal(s: dict, name: str, errors: list) -> None:
    """Each sentence names the animation step that shows it; the revision line comes with the last step."""
    remember = s.get("remember", "")
    if bool(remember) == (s["kind"] in NO_REMEMBER):
        errors.append(f"{name}: 'remember' is {'not used on this kind of slide' if remember else 'empty'}")
    if len(remember.split()) > MAX_REMEMBER:
        errors.append(f"{name}: remember has {len(remember.split())} words, limit {MAX_REMEMBER}")
    shown = [int(n) for step in s["animation"] for n in re.findall(r"\[Text (\d+)\]", step)]
    if shown != list(range(1, len(s["text"]) + 1)):
        errors.append(f"{name}: animation must show [Text 1] to [Text {len(s['text'])}] once each, in order; found {shown}")
    if remember and [i for i, step in enumerate(s["animation"]) if "[Remember]" in step] != [len(s["animation"]) - 1]:
        errors.append(f"{name}: [Remember] belongs in the last animation step only")


def _check_topics(topics: list[dict], slides: list[dict], errors: list, warnings: list) -> None:
    if not 3 <= len(topics) <= 8:
        errors.append(f"{len(topics)} topics; allowed: 3 to 8")
    order = [t["n"] for t in topics]
    if [s["topic"] for s in slides if s["kind"] == "outline"] != order:
        errors.append("every topic needs exactly one outline slide, in road-map order")
    for t in topics:
        words = len(" ".join(t["take_home"]).split())
        if not 1 <= len(t["take_home"]) <= 3 or words > MAX_TAKE_HOME:
            errors.append(f"topic {t['n']}: take-home needs 1 to 3 points and at most {MAX_TAKE_HOME} words (has {words})")
        own = [s["kind"] for s in slides if s["topic"] == t["n"]]
        if own[:1] != ["outline"]:
            errors.append(f"topic {t['n']}: does not start with its outline")
        if not {"goal", "before_after"} & set(own):
            warnings.append(f"topic {t['n']}: no 'what we want' and no before/after slide")
        if "limits" not in own:
            warnings.append(f"topic {t['n']}: no limits slide")
    numbered = [s["topic"] for s in slides if s["topic"]]
    if numbered != sorted(numbered) or set(numbered) - set(order):
        errors.append("slides of one topic must stand together, in road-map order")


def _check_flow(slides: list[dict], errors: list, warnings: list) -> None:
    pictured: set[str] = set()
    defined: set[str] = set()
    for before, s in zip([None, *slides], slides):
        if s["kind"] == "analogy":
            pictured.add(s["concept"])
        elif s["kind"] in ("definition", "signal", "before_after") and s["concept"] not in pictured:
            errors.append(f"{s['id']}: '{s['concept']}' has no analogy animation before this {s['kind']} slide")
        if s["kind"] == "definition":
            defined.add(s["concept"])
        elif s["kind"] in ("signal", "before_after") and s["concept"] not in defined:
            errors.append(f"{s['id']}: shows the signal of '{s['concept']}' before its definition")
        if OLD_STYLE.search(" ".join([s["headline"], *s["text"], *s["labels"], s.get("remember", "")])):
            errors.append(f"{s['id']}: Stop and Try or quiz wording; the lecturer dropped it")
        if before and s["format"] and s["format"] == before["format"] and not {s["kind"], before["kind"]} & STRUCTURAL:
            warnings.append(f"{s['id']}: same format {s['format']} as the slide before")
    body = [s for s in slides if s["kind"] not in STRUCTURAL | {"analogy"}]
    for code in FORMATS:
        share = sum(s["format"] == code for s in body)
        if body and share > 0.3 * len(body):
            warnings.append(f"format {code} on {share} of {len(body)} content slides")


def _on_screen(slide: dict, words: list[str]) -> bool:
    # The revision line of an analogy may name the term that the next slides define.
    remember = "" if slide["kind"] == "analogy" else slide.get("remember", "")
    shown = " ".join([slide["headline"], *slide["text"], *slide["labels"], remember])
    return any(re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", shown, re.I) for w in words)


def _check_terms(terms: list[dict], required: list[dict], slides: list[dict], errors: list) -> None:
    """Every technical term is defined on a definition slide, before any other content slide shows it."""
    given = {x["term"]: x for x in terms}
    position = {s["id"]: i for i, s in enumerate(slides)}
    for need in required:
        term = given.get(need["term"])
        if not term or term.get("slide") not in position:
            errors.append(f"term '{need['term']}' has no definition slide")
            continue
        at = position[term["slide"]]
        if slides[at]["kind"] != "definition" or not _on_screen(slides[at], need["words"]):
            errors.append(f"term '{need['term']}': slide {term['slide']} is no definition slide that shows the term")
        if not term.get("meaning"):
            errors.append(f"term '{need['term']}': meaning is empty")
        for s in slides[:at]:
            if s["kind"] not in STRUCTURAL | {"why"} and s["concept"] != "overview" and _on_screen(s, need["words"]):
                errors.append(f"{s['id']}: shows '{need['term']}' before its definition on {term['slide']}")


def reading_copy(board: dict) -> str:
    """The storyboard as compact text: about 30 % shorter than the JSON."""
    lines = [f"# {board['title']}", ""]
    lines += [f"Topic {t['n']}: {t['name']}. Take-home: {' '.join(t['take_home'])}" for t in board["topics"]]
    clock = 0.0
    for n, s in enumerate(board["slides"], 1):
        clock += float(s["minutes"])
        lines += ["", f"## {n}. `{s['id']}` topic {s['topic']}, {s['kind']}, {s['minutes']} min (ends at {clock:g})", f"**{s['headline']}**"]
        for name, value in (("Text", " / ".join(s["text"])), ("Labels", " / ".join(s["labels"])), ("Remember", s.get("remember", "")), ("Screen", s["visual"]),
                            ("Steps", " > ".join(s["animation"])), ("Slider", s["controls"]), ("Data", s["data"]),
                            ("Why here", s["rationale"]), ("Talk", " | ".join(s["talk"]))):
            if value:
                lines.append(f"{name}: {value}")
    return "\n".join(lines) + "\n"


# ---------- Excel ----------

def build(board: dict, evidence: list[dict], items: dict[str, str], minutes: int, notes: list[str], out: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    head_fill, head_font = PatternFill("solid", fgColor="123B63"), Font(bold=True, color="FFFFFF")
    wrap = Alignment(wrap_text=True, vertical="top")
    book = Workbook()

    def table(sheet, columns, rows, start=1):
        """Write a table of text; columns are (heading, width)."""
        for c, (title, width) in enumerate(columns, 1):
            cell = sheet.cell(start, c, title)
            cell.fill, cell.font, cell.alignment = head_fill, head_font, Alignment(wrap_text=True, vertical="center")
            sheet.column_dimensions[get_column_letter(c)].width = max(width, sheet.column_dimensions[get_column_letter(c)].width
                                                                       if start > 1 else 0)
        for r, row in enumerate(rows, start + 1):
            for c, value in enumerate(row, 1):
                cell = sheet.cell(r, c, value)
                cell.alignment = wrap
                # Text such as "= 3 V" must not become a formula, except the formulas made here.
                if isinstance(value, str) and value.startswith("=") and not value.startswith(("=ROW(", "=LEN(")):
                    cell.data_type = "s"
            lines = max((_lines(v, sheet.column_dimensions[get_column_letter(c)].width) for c, v in enumerate(row, 1)), default=1)
            sheet.row_dimensions[r].height = min(409, 15 * lines + 6)

    def dropdown(sheet, column, values, first, last):
        rule = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
        sheet.add_data_validation(rule)
        rule.add(f"{column}{first}:{column}{last}")

    # Overview
    sheet = book.active
    sheet.title = "Overview"
    relevance = board["relevance"]
    intro = [("Lecture", board["title"]), ("Is it still relevant?", relevance["verdict"]), ("Why", relevance["why"]),
             ("What speaks against it", relevance["against"]),
             ("How to edit", "Change any cell on the sheet Storyboard. Status: Approved = keep as it is, Change = write what you want in "
                             "'Your comment', Drop = remove. Save and close the file when you are done. Insert or move whole rows to change the order; leave the ID of a new row "
                             "empty. 'Words' turns red above 60. On 'Plan changes' choose Accept or Reject."),
             ("Text and animation", "Each sentence appears with the animation step it explains, so no answer is shown before the picture. "
                                    "[Text 2] in a step means: the second line of the text appears here."),
             ("Remember", "One line for revision, shown with the last step. The sheet Revision collects them for the students.")]
    sheet.column_dimensions["A"].width, sheet.column_dimensions["B"].width = 24, 90
    for r, (key, value) in enumerate(intro, 1):
        sheet.cell(r, 1, key).font = Font(bold=True)
        sheet.cell(r, 1).alignment = sheet.cell(r, 2, value).alignment = wrap
        sheet.row_dimensions[r].height = 15 * _lines(value, 90) + 6
    first = len(intro) + 2
    table(sheet, [("Topic", 24), ("Take-home message (draft, please approve)", 90), ("Lesson plan", 14), ("Minutes", 9)],
          [(f"{t['n']}. {t['name']}", "\n".join(t["take_home"]), ", ".join(t["covers"]), None) for t in board["topics"]], first)
    letters = {field: get_column_letter(i) for i, (field, *_) in enumerate(COLUMNS, 1)}

    def total(condition: str) -> str:
        area = lambda f: f"Storyboard!${letters[f]}$2:${letters[f]}$400"
        return f'=SUMIFS({area("minutes")},{area("status")},"<>Drop"{condition.format(area("topic"))})'

    for i, t in enumerate(board["topics"], first + 1):
        sheet.cell(i, 4, total(f',{{}},{t["n"]}'))
    end = first + len(board["topics"]) + 1
    for r, (key, value) in enumerate([("Opening and closing", total(",{},0")), ("Whole lecture", total(""))], end):
        sheet.cell(r, 1, key).font = Font(bold=True)
        sheet.cell(r, 4, value)

    # Storyboard
    sheet = book.create_sheet("Storyboard")
    rows = []
    links = {e["id"]: e["url"] for e in evidence}
    for r, s in enumerate(board["slides"], HEADER_ROW + 1):
        count = "+".join(_words_formula(f"{letters[f]}{r}") for f in ("headline", "text", "labels", "remember"))
        special = {"no": f"=ROW()-{HEADER_ROW}", "words": "=" + count, "status": s.get("status") or "Draft",
                   "comment": s.get("comment", ""), "plan_names": "\n".join(f"{k[:3]} {items[k]}" if k[0].isdigit() else f"{k} {items[k]}" for k in s["plan_refs"] if k in items),
                   "sources": "\n".join(links[e] for e in s["evidence"] if e in links),
                   "minutes": float(s["minutes"]), "topic": int(s["topic"])}
        rows.append([special[f] if f in special else _cell_text(f, s.get(f, ""), is_list) for f, _, _, is_list in COLUMNS])
    table(sheet, [(title, width) for _, title, width, _ in COLUMNS], rows)
    last = HEADER_ROW + len(rows)
    sheet.freeze_panes = f"{letters['text']}{HEADER_ROW + 1}"
    sheet.auto_filter.ref = f"A{HEADER_ROW}:{get_column_letter(len(COLUMNS))}{last}"
    for field, values in (("status", STATUSES), ("kind", KINDS), ("stage", STAGES), ("format", FORMATS)):
        dropdown(sheet, letters[field], values, HEADER_ROW + 1, last + 60)
    for field in ("headline", "text", "labels", "remember"):
        for r in range(HEADER_ROW + 1, last + 1):
            sheet[f"{letters[field]}{r}"].fill = PatternFill("solid", fgColor="FFF9E5")
    for r in range(HEADER_ROW + 1, last + 1):
        sheet[f"{letters['headline']}{r}"].font = Font(bold=True)
    exempt = ",".join(f'${letters["kind"]}2="{k}"' for k in sorted(STRUCTURAL))
    paint = lambda color: PatternFill("solid", bgColor=color)
    sheet.conditional_formatting.add(f"{letters['words']}2:{letters['words']}{last + 60}", FormulaRule(
        formula=[f"AND(${letters['words']}2>{MAX_WORDS},NOT(OR({exempt})))"], fill=paint("F4A6A0")))
    for kinds, color in ((("why",), "FCE0C2"), (("analogy",), "D9F0DC"), (("goal", "before_after"), "E6DDF4"),
                         (("signal",), "D6E8FA"), (("definition", "method"), "FFF0A8"), (tuple(STRUCTURAL), "E3E6EA")):
        test = ",".join(f'${letters["kind"]}2="{k}"' for k in sorted(kinds))
        sheet.conditional_formatting.add(f"{letters['kind']}2:{letters['kind']}{last + 60}",
                                         FormulaRule(formula=[f"OR({test})"], fill=paint(color)))
    for status, color in (("Approved", "BFE5C5"), ("Change", "FFE08A"), ("Drop", "D0D0D0")):
        sheet.conditional_formatting.add(f"{letters['status']}2:{letters['status']}{last + 60}",
                                         FormulaRule(formula=[f'${letters["status"]}2="{status}"'], fill=paint(color)))

    # Revision: linked to the storyboard, so an edited line changes here too
    sheet = book.create_sheet("Revision")
    names = {t["n"]: f"{t['n']}. {t['name']}" for t in board["topics"]}
    maths = {}
    for x in board.get("terms", []):
        maths.setdefault(x["slide"], []).append(f"{x['term']}: {x.get('maths') or x['meaning']}")
    lines = [(r, s) for r, s in enumerate(board["slides"], HEADER_ROW + 1) if s.get("remember")]
    table(sheet, [("Topic", 26), ("Slide", 7), ("What the slide says", 46), ("Remember", 62), ("Term and basic maths", 62)],
          [[names.get(s["topic"], "Opening"), r - HEADER_ROW, s["headline"], s["remember"], "\n".join(maths.get(s["id"], []))] for r, s in lines])
    for at, (r, s) in enumerate(lines, 2):
        for column, field in (("C", "headline"), ("D", "remember")):
            sheet[f"{column}{at}"] = f"=Storyboard!{letters[field]}{r}"
        sheet[f"D{at}"].font = Font(bold=True)
    sheet.freeze_panes = "A2"

    # Evidence, plan changes, checks
    sheet = book.create_sheet("Evidence")
    used = {ref: [s["id"] for s in board["slides"] if ref in s["evidence"]] for ref in [e["id"] for e in evidence]}
    table(sheet, [("ID", 6), ("Claim", 48), ("For or limit", 10), ("Who", 24), ("Source", 36), ("Year", 7), ("Type", 13),
                  ("Link", 36), ("Words from the source", 44), ("Checked", 10), ("What the check found", 40), ("Used on", 28)],
          [[e["id"], e["claim"], e["role"], e["who"], e["source"], e["year"], e["type"], e["url"], e["quote"],
            e.get("checked", ""), e.get("check_note", ""), "\n".join(used[e["id"]])] for e in evidence])
    for r, e in enumerate(evidence, 2):
        if e["url"].startswith("http"):
            sheet.cell(r, 8).hyperlink = e["url"]
            sheet.cell(r, 8).font = Font(color="0563C1", underline="single")
    sheet.freeze_panes = "C2"

    sheet = book.create_sheet("Definitions")
    table(sheet, [("Term", 24), ("Meaning in plain words", 70), ("Basic maths", 44), ("Example", 50), ("Defined on slide", 30)],
          [[x["term"], x["meaning"], x.get("maths", ""), x.get("example", ""), x["slide"]] for x in board.get("terms", [])])
    sheet.freeze_panes = "B2"

    if board.get("review"):
        sheet = book.create_sheet("Review")
        table(sheet, [("Slide", 28), ("Reviewer says", 12), ("Follows the teaching philosophy?", 44), ("Feedback", 60),
                      ("Claude's decision", 14), ("Reason or change", 60)],
              [[x["slide"], x["verdict"], x["philosophy"], x["feedback"], x["decision"], x["reason"]] for x in board["review"]])
        sheet.freeze_panes = "B2"

    sheet = book.create_sheet("Plan changes")
    changes = board.get("plan_changes", [])
    table(sheet, [(title, width) for _, title, width in CHANGE_COLUMNS],
          [[c.get("decision", ""), c["type"], str(c["item"]), c["current"], c["proposed"], c["reason"],
            ", ".join(c.get("evidence", []))] for c in changes])
    dropdown(sheet, "A", ["Accept", "Reject", "Discuss"], 2, len(changes) + 30)
    sheet.freeze_panes = "A2"

    sheet = book.create_sheet("Coverage")
    where = lambda key: [f"{n}. {s['id']}" for n, s in enumerate(board["slides"], 1) if key in s["plan_refs"]]
    def reason(key):
        """The item's own why slide, its picture and its source."""
        own = [(n, s) for n, s in enumerate(board["slides"], 1) if s["plan_refs"][:1] == [key]]
        whys = [(n, s) for n, s in own if s["kind"] == "why" and s["headline"].startswith("Why ")]
        n, s = whys[-1] if whys and "." in key else (None, None)
        pictures = [f"{m}. {x['headline']}" for m, x in enumerate(board["slides"], 1) if x["kind"] == "analogy" and key in x["plan_refs"]]
        return [f"{n}. {s['headline']}" if s else "", "\n".join(links[e] for e in s["evidence"]) if s else "", "\n".join(pictures)]
    table(sheet, [("Lesson plan", 12), ("Item", 40), ("Why learn it (slide)", 50), ("Source of the reason", 46), ("Analogy", 44), ("Slides (as generated)", 40)],
          [[key, text, *reason(key), "\n".join(where(key))] for key, text in items.items()])
    sheet.freeze_panes = "A2"
    at = len(items) + 3
    sheet.cell(at, 1, "Open warnings").font = Font(bold=True)
    for r, note in enumerate(notes or ["none"], at + 1):
        sheet.cell(r, 2, note).alignment = wrap

    for sheet in book:
        sheet.page_setup.orientation, sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = "landscape", 1, 0
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
    book.active = 1
    book["Overview"].sheet_view.tabSelected = False
    book.save(out)


def _cell_text(field: str, value, is_list: bool):
    if not is_list:
        return value
    if field in ("plan_refs", "evidence"):
        return ", ".join(value)
    if field == "animation":
        return "\n".join(f"{i}. {step}" for i, step in enumerate(value))
    return "\n".join(value) if field in ("text", "labels") else "\n".join(f"• {point}" for point in value)


def _words_formula(cell: str) -> str:
    flat = f'TRIM(SUBSTITUTE({cell},CHAR(10)," "))'
    return f'LEN({flat})-LEN(SUBSTITUTE({flat}," ",""))+(LEN({flat})>0)'


def _lines(value, width: float) -> int:
    if not isinstance(value, str) or value.startswith("="):
        return 1
    return sum(max(1, math.ceil(len(line) / (width * 0.95))) for line in value.split("\n"))


def read(path: Path, original: dict) -> dict:
    from openpyxl import load_workbook

    book = load_workbook(path)
    sheet = book["Storyboard"]
    fields = {title: (field, is_list) for field, title, _, is_list in COLUMNS}
    header = [fields.get(c.value) for c in sheet[HEADER_ROW]]
    slides = []
    for row in sheet.iter_rows(min_row=HEADER_ROW + 1, values_only=True):
        slide = {}
        for spec, value in zip(header, row):
            if spec is None or spec[0] in COMPUTED:
                continue
            field, is_list = spec
            slide[field] = _split(field, value) if is_list else ("" if value is None else value)
        if not any(slide.get(f) for f in ("headline", "id", "visual", "comment")):
            continue
        slide = {k: str(v).strip() if not isinstance(v, (list, int, float)) else v for k, v in slide.items()}
        slide["minutes"], slide["topic"] = float(slide["minutes"] or 0), int(slide["topic"] or 0)
        slide["id"] = slide["id"] or re.sub(r"[^a-z0-9]+", "-", slide["headline"].lower()).strip("-")[:48].strip("-")
        slides.append(slide)

    changes = []
    for row in book["Plan changes"].iter_rows(min_row=2, max_col=len(CHANGE_COLUMNS), values_only=True):
        if any(row):
            change = {field: "" if value is None else str(value) for (field, *_), value in zip(CHANGE_COLUMNS, row)}
            change["evidence"] = _split("evidence", change["evidence"])
            changes.append(change)

    # Names and take-home messages may have been edited on the overview.
    topics = []
    overview = {str(r[0]).split(".")[0]: r for r in book["Overview"].iter_rows(max_col=2, values_only=True)
                if r[0] and re.match(r"\d+\. ", str(r[0]))}
    for t in original["topics"]:
        name, take_home = overview.get(str(t["n"]), (f"{t['n']}. {t['name']}", "\n".join(t["take_home"])))
        topics.append({**t, "name": name.split(". ", 1)[1], "take_home": _split("text", take_home)})
    return {**original, "topics": topics, "slides": slides, "plan_changes": changes}


def _split(field: str, value) -> list[str]:
    if value is None:
        return []
    parts = re.split(r"[,\n]", str(value)) if field in ("plan_refs", "evidence") else str(value).split("\n")
    if field == "animation":
        parts = [re.sub(r"^\s*\d+\.\s+", "", p) for p in parts]
    elif field == "talk":
        parts = [re.sub(r"^\s*•\s*", "", p) for p in parts]
    return [p.strip() for p in parts if p.strip()]


# ---------- command line ----------

def put_away(workbook: Path) -> None:
    """The lecturer wants one workbook only. The one before is kept in the archive, never overwritten."""
    if workbook.exists():
        archive = workbook.parent / "_work" / "old_workbooks"
        archive.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(workbook.stat().st_mtime).strftime("%Y-%m-%d_%H%M%S")
        try:
            workbook.rename(archive / f"storyboard_{stamp}.xlsx")
        except PermissionError:
            sys.exit(f"{workbook.name} is open in Excel. Ask the lecturer to save and close it, then run read.")


def unread_edits(workbook: Path) -> bool:
    """True when the workbook is not the one that build wrote and read has not taken its content yet."""
    seen = workbook.parent / "_work" / "workbook_seen.txt"
    return workbook.exists() and seen.exists() and seen.read_text(encoding="utf-8") != fingerprint(workbook)


def mark_seen(workbook: Path) -> None:
    (workbook.parent / "_work").mkdir(exist_ok=True)
    (workbook.parent / "_work" / "workbook_seen.txt").write_text(fingerprint(workbook), encoding="utf-8")


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["plan", "check", "text", "build", "read"])
    parser.add_argument("part")
    parser.add_argument("--against", help="earlier JSON in storyboard/; approved slides must be unchanged")
    parser.add_argument("--xlsx", help="another workbook to read")
    args = parser.parse_args()
    folder = part_folder(args.part)
    work = folder / "storyboard"
    items, minutes = lesson_plan(folder)

    if args.command == "plan":
        print("\n".join(f"{key:8} {text}" for key, text in items.items()))
        print(f"\n{len(items)} items, {minutes} minutes without the break")
        return

    board = load(work / "draft.json")
    if args.command == "text":
        (work / "reading.md").write_text(reading_copy(board), encoding="utf-8")
        print(f"Written: {work / 'reading.md'}")
        return
    if args.command == "read":
        source = Path(args.xlsx) if args.xlsx else work / "storyboard.xlsx"
        if not source.exists():
            sys.exit(f"Missing: {source}")
        edited = read(source, board)
        (work / "edited.json").write_text(json.dumps(edited, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.xlsx:
            mark_seen(source)
        counts = {x: sum(s["status"] == x for s in edited["slides"]) for x in STATUSES}
        print(f"{source.name} -> {work / 'edited.json'}: {len(edited['slides'])} slides, {counts}")
        board = edited

    evidence = load(work / "evidence.json")
    previous = load(work / args.against) if args.against else None
    required = load(work / "terms.json") if (work / "terms.json").exists() else []
    errors, warnings = check(board, evidence, items, minutes, previous, required)
    if args.command == "build" and not errors:
        out = work / "storyboard.xlsx"
        if unread_edits(out):
            sys.exit(f"{out.name} was edited and not read yet. Run: storyboard.py read {args.part}, and continue from edited.json")
        put_away(out)
        build(board, evidence, items, minutes, warnings, out)
        mark_seen(out)
        print(f"Written: {out}")
    for label, lines in (("ERROR", errors), ("warning", warnings)):
        for line in lines:
            print(f"{label}: {line}")
    print(f"{len(board['slides'])} slides, {len(errors)} errors, {len(warnings)} warnings")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
