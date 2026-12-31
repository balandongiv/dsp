"""Picture slides (why, analogy) with ChatGPT Sol under the shared brief and minimum level of the lecture-storyboard skill.

  python scene_queue.py status
  python scene_queue.py run 1 [2 ...] | all [--lanes 2] [--size 3]     by topic
  python scene_queue.py redo <id> ... --note FILE                      FILE: lines "id: remark"
make_slides.py puts every checked answer from scenes/jobs/<id>/out into the deck.

Composition per slide: scenes/directions.txt ("id: text"). Done = the three files pass scene.py check. A stopped run is simply started again.
Logins as in astra_queue.py (tools/logins.json)."""
import argparse, contextlib, datetime, io, json, queue, re, sys, threading, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
TOOLS = Path(__file__).resolve().parent
HTML, REPO = TOOLS.parent, TOOLS.parents[3]
SKILL = REPO / ".claude/skills/lecture-storyboard"
sys.path.insert(0, str(SKILL / "scripts"))
import scene
PART, JOBS = HTML.parent.name, HTML / "scenes/jobs"
read = scene.slide
scene.slide = lambda part, sid: {"remember": "", "rationale": "", "labels": []} | read(part, sid)   # empty fields are left out in this board
board = HTML.parent / "storyboard"
rows = json.loads((board / "edited.json" if (board / "edited.json").exists() else board / "draft.json").read_text("utf-8"))["slides"]
where = dict(line.split(": ", 1) for line in (HTML / "scenes/directions.txt").read_text("utf-8").splitlines() if ": " in line)
ids = [s["id"] for s in rows if s["id"] in where]
topic = {s["id"]: str(s["topic"]) for s in rows}


def passed(sid):
    out = JOBS / sid / "out"
    if not (out / "scene.js").exists(): return False
    try:
        with contextlib.redirect_stdout(io.StringIO()): return not scene.check(out, sid)
    except (SystemExit, ValueError, KeyError): return False


def handoff(name, todo, notes):
    parts = [f"# {len(todo)} animated picture scenes", "Each slide has its own complete brief. Work slide by slide: read the brief, draw, check, look at the picture, improve, save, then the next. "
             "Give every slide the same care; you may be cut off, and only saved files count. The lecturer's level is the attached reference.png. "
             "Rendering: Firefox headless is on this computer; if it does not start in your sandbox, check coordinates by calculation instead and do not lose time with it. "
             "**Seen in the first round, avoid it:** a sentence needs about 24 px per character and wraps at whole words, so plan one spare line; a plate adds 16 px above and below; at least 24 px between two sentences and between a sentence and any drawing or label. "
             "In every step something keeps moving for as long as the slide is open, also when the main action of the step is finished. Results of a step stay visible. "
             "**No invention:** no value, event or result that the brief does not state. Do not commit, change nothing outside the out folders.", ""]
    for sid in todo:
        parts.append(f"- `{(JOBS / sid / 'prompt.md').relative_to(REPO).as_posix()}` -> `out/` beside it" +
                     (f"\n  **Your earlier version stands there. Improve that version, keep what is good.** Remarks: {notes.get(sid, 'raise the drawing to the level')}" if notes else ""))
    parts.append("\nFinish with one line per slide: id, what moves, anything unsure.")
    (REPO / "agent_board/handoffs" / f"p6-scene-{name}.md").write_text("\n".join(parts), "utf-8")
    return f"p6-scene-{name}.md"


def run(jobs, lanes, notes, force):
    import astra_queue as q
    accounts, spent = q.logins(), set()

    def lane(k):
        while accounts and len(spent) < len(accounts):
            try: name, todo = jobs.get_nowait()
            except queue.Empty: return
            todo = [i for i in todo if force or not passed(i)]
            for a in [a for a in accounts if a["name"] not in spent]:
                if not todo: break
                before = {i: (JOBS / i / "out/scene.js").stat().st_mtime for i in todo if (JOBS / i / "out/scene.js").exists()}
                for i in todo: (JOBS / i / "out").mkdir(parents=True, exist_ok=True)
                print(f"{name}: {todo} on {a['name']}", flush=True)
                shots = [HTML / f"shots/{i}.png" for i in todo if notes and (HTML / f"shots/{i}.png").exists()]
                rc, tokens, limit = q.launch(f"p6-scene-{name}", handoff(name, todo, notes), a, [SKILL / "assets/scene_reference/reference.png", *shots], own=False)
                made = [i for i in todo if passed(i) and (JOBS / i / "out/scene.js").stat().st_mtime != before.get(i)]
                q.record(batch=f"scene-{name}", model=q.MODEL, login=a["name"], asked=len(todo), made=len(made), tokens=tokens, result="limit reached" if limit else f"rc={rc}")
                print(f"{name}: {len(made)} of {len(todo)}, {tokens} tokens, {'LIMIT' if limit else rc}", flush=True)
                if not limit: break
                spent.add(a["name"]); todo = [i for i in todo if i not in made]
    lanes = [threading.Thread(target=lane, args=(k,)) for k in range(lanes)]
    for t in lanes: t.start(); time.sleep(3)
    for t in lanes: t.join()
    if len(spent) == len(accounts): print("ALL LOGINS EMPTY. Start the same command again later."); sys.exit(75)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("status", "run", "redo")); p.add_argument("what", nargs="*")
    p.add_argument("--lanes", type=int, default=2); p.add_argument("--size", type=int, default=3); p.add_argument("--note", type=Path)
    a = p.parse_args()
    if a.command == "status":
        for t in sorted(set(topic[i] for i in ids)):
            mine = [i for i in ids if topic[i] == t]; left = [i for i in mine if not passed(i)]
            print(f"topic {t}: {len(mine) - len(left)}/{len(mine)} missing: {', '.join(left) or 'none'}")
        sys.exit()
    (HTML / "scenes/directions.json").write_text(json.dumps(where, indent=1, ensure_ascii=False), "utf-8")
    chosen = [i for i in ids if i in a.what or topic[i] in a.what or a.what == ["all"]]
    notes = dict(l.split(": ", 1) for l in a.note.read_text("utf-8").splitlines() if ": " in l) if a.note else {}
    if a.command == "run": chosen = [i for i in chosen if not passed(i)]
    for i in chosen:
        with contextlib.redirect_stdout(io.StringIO()): scene.brief(PART, i, True)
    jobs = queue.Queue()
    for k in range(0, len(chosen), a.size): jobs.put((f"{datetime.datetime.now():%d%H%M}-{k}", chosen[k:k + a.size]))
    run(jobs, a.lanes, notes, a.command == "redo")
