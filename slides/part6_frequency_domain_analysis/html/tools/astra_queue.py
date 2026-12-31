"""Build the scenes with Codex (model and level: MODEL, EFFORT below) in parallel, cheaply, and so that any login can go on where another stopped.

  python astra_queue.py status                      what is done, what is left, tokens used
  python astra_queue.py run pilot                   the pilot batch
  python astra_queue.py run all [--lanes 2]         all remaining batches, one lane per login
  python astra_queue.py redo <slide-id> ... [--note FILE] [--image FILE ...]   improve finished scenes with remarks and pictures

A slide is done when js/bodies/<id>.js exists and passes try_scene.js. Nothing else is remembered, so a stopped run is simply
started again: each batch is packed anew with only the slides that are missing. Logins: tools/logins.json, else agent_board/codex_accounts.json.
"""
import argparse, datetime, json, os, queue, re, subprocess, sys, threading, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
TOOLS = Path(__file__).resolve().parent
HTML = TOOLS.parent
DECK = HTML / "part6_frequency_domain_analysis"
REPO = HTML.parents[2]
AB = REPO / "agent_board"
STATE = HTML / "astra_runs.json"
MODEL, EFFORT = "gpt-6.2-sol", "medium"      # the lecturer's choice of 2026-12-30; the pilot was made by gpt-6.3-astra, low
PILOT = ["iberian-grid", "motor-multiples", "why-bearing-length", "hand-dft", "taper-leakage", "push-in-step"]
SIZE = 8
BOARD = HTML.parent / "storyboard"
board = json.loads((BOARD / "edited.json" if (BOARD / "edited.json").exists() else BOARD / "draft.json").read_text(encoding="utf-8"))
rows = [s for s in board["slides"] if s["kind"] not in ("cover", "roadmap", "outline")]
row = {s["id"]: s for s in rows}
evidence = {e["id"]: e for e in json.loads((BOARD / "evidence.json").read_text(encoding="utf-8"))}
lock = threading.Lock()


def body(i): return DECK / f"js/bodies/{i}.js"


def good(ids):
    ids = [i for i in ids if body(i).exists()]
    if not ids: return set()
    out = subprocess.run(["node", str(TOOLS / "try_scene.js"), *ids], capture_output=True, text=True, encoding="utf-8").stdout
    return set(re.findall(r"^ok\s+(\S+)", out, re.M))


def batches():
    """Pilot, opening, then per topic: g = graph slides (canvas kit). Picture slides (why, analogy) go through scene_queue.py instead."""
    result = {"pilot-1": PILOT[::2], "pilot-2": PILOT[1::2]}
    for topic in sorted({s["topic"] for s in rows}):
        ids = [s["id"] for s in rows if s["topic"] == topic and s["id"] not in PILOT and (topic == 0 or s["kind"] not in ("why", "analogy"))]
        if not ids: continue
        n = max(1, round(len(ids) / SIZE))
        for k in range(n):
            result[f"{'g' if topic else 't'}{topic}-{k + 1}"] = ids[k * len(ids) // n:(k + 1) * len(ids) // n]
    return result


def state(): return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else []


def record(**entry):
    with lock:
        runs = state() + [dict(time=datetime.datetime.now().isoformat(timespec="seconds"), **entry)]
        STATE.write_text(json.dumps(runs, indent=1, ensure_ascii=False), encoding="utf-8")


def describe(i):
    s, order = row[i], [x["id"] for x in rows]
    n = order.index(i)
    out = [f"### `{i}`  ({s['kind']}, {len(s['animation'])} steps)", f"Headline on the slide: {s['headline']}"]
    out += [f"Text {k}: {t}" for k, t in enumerate(s["text"], 1)]
    if s.get("remember"): out.append(f"Remember: {s['remember']}")
    out += [f"Labels: {', '.join(s['labels']) or 'none'}", f"Scene: {s['visual']}", *(f"{k}. {a}" for k, a in enumerate(s["animation"], 1))]
    if s["controls"]: out.append(f"Controls: {s['controls']}")
    for e in (evidence[x] for x in s["evidence"] if x in evidence):
        out.append(f"Source: {e['claim']} CHECK NOTE: {e.get('check_note', '')}")
    out.append("Scene before: " + (row[order[n - 1]]["visual"][:110] if n else "none"))
    return "\n".join(out)


def compositions(ids):
    """What finished scenes look like, so that parallel workers do not all choose the same arrangement."""
    lines = []
    for s in rows:
        if s["id"] in ids or not body(s["id"]).exists(): continue
        found = re.search(r"//\s*composition:\s*(.+)", body(s["id"]).read_text(encoding="utf-8")[:600])
        if found: lines.append(f"- `{s['id']}` (topic {s['topic']}): {found[1].strip()}")
    return "## Compositions already used\n" + "\n".join(lines[-45:]) if lines else ""


def pack(name, ids, note="", browser=""):
    deck = DECK.relative_to(REPO).as_posix()
    brief = (TOOLS / "astra_brief.md").read_text(encoding="utf-8")
    brief = brief.replace("{deck}", deck).replace("{tools}", TOOLS.relative_to(REPO).as_posix()).replace("<batch>", name).replace("{browser}", browser)
    look = TOOLS / "pilot_remarks.md"
    note = "\n".join(l for l in note.splitlines() if not l.startswith("- `") or l[3:].split("`")[0] in ids)
    parts = [brief, (TOOLS / "style/style.md").read_text(encoding="utf-8"), "## Remarks on this work\n" + note if note else "",
             look.read_text(encoding="utf-8") if look.exists() else "",
             compositions(ids), (TOOLS / "KIT.md").read_text(encoding="utf-8"), f"# Your slides ({len(ids)})", *map(describe, ids)]
    file = f"p6-astra-{name}.md"
    (AB / "handoffs" / file).write_text("\n\n".join(p for p in parts if p), encoding="utf-8")
    return file


def logins():
    """tools/logins.json counts for this deck only and wins over the shared list, so that no other work uses those logins."""
    own = TOOLS / "logins.json"
    c = json.loads((own if own.exists() else AB / "codex_accounts.json").read_text(encoding="utf-8"))
    return [a for a in c["accounts"] if Path(a["home"], "auth.json").exists()]


def launch(agent, file, account, images=(), own=True):
    images = [*([str(TOOLS / 'style/reference.png'), str(TOOLS / 'style/timeseries.png')] if own else []), *map(str, images)]
    log, done = AB / f"logs/{agent}.log", AB / f"logs/{agent}.exit.json"
    done.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "ORCA_CODEX_HOME"} | {"CODEX_HOME": account["home"]}
    cmd = ["pwsh", "-File", str(AB / "launch_codex.ps1"), agent, file, EFFORT, "-Model", MODEL]
    if images: cmd += ["-Image", ",".join(images)]
    subprocess.run(cmd, env=env, cwd=REPO, check=True, stdout=subprocess.DEVNULL)
    while not done.exists(): time.sleep(4)
    text = log.read_text(encoding="utf-8", errors="replace")
    used = re.findall(r"tokens used\s*\n\s*([\d,]+)", text)
    limit = bool(re.search(r"^ERROR.*(usage limit|out of credits|quota|rate limit)", text, re.M))
    return json.loads(done.read_text(encoding="utf-8-sig"))["rc"], int(used[-1].replace(",", "")) if used else None, limit


def notes():
    """The note a new session or a new login reads first."""
    import scene_queue
    pictures = [s["id"] for s in rows if s["id"] in scene_queue.where]
    ok, plan = good([s["id"] for s in rows if s["id"] not in pictures]) | {i for i in pictures if scene_queue.passed(i)}, batches()
    lines = ["# Part 6 HTML: where the work stands", f"Written by `astra_queue.py` on {datetime.datetime.now():%Y-%m-%d %H:%M}.", "",
             f"**{len(ok)} of {len(rows)} scenes done.** Files on disk are the only memory; a stopped run loses at most the scene it was drawing.", "",
             "## Go on", "1. New ChatGPT login: add its folder to `tools/logins.json` (name, home; counts for this deck only), after `codex login` in that folder.",
             "2. `C:/Users/balan/anaconda3/python.exe slides/part6_frequency_domain_analysis/html/tools/astra_queue.py run all`",
             "   Picture slides (why, analogy): `tools/scene_queue.py status`, then `run all` (own brief and minimum level; compositions in `scenes/directions.txt`).",
             "3. `tools/make_slides.py` (adds the new scenes to index.html), then `tools/frames.py <ids>` and look at the pictures.", "",
             "| Batch | Done | Missing |", "|---|---|---|"]
    for name, ids in plan.items():
        missing = [i for i in ids if i not in ok]
        lines.append(f"| {name} | {len(ids) - len(missing)}/{len(ids)} | {', '.join(missing) or 'none'} |")
    lines += ["", "## Runs", "| Time | Batch | Model | Login | Slides | Tokens | Result |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['time']} | {r['batch']} | {r.get('model', 'gpt-6.3-astra')} | {r['login']} | {r['made']}/{r['asked']} | {r['tokens'] or '?'} | {r['result']} |" for r in state()]
    (HTML / "PROGRESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ok, plan


def work(jobs, lanes, note="", images=()):
    accounts, spent = logins(), set()
    if not accounts: raise SystemExit("no Codex login found")

    def lane(k):
        while True:
            try: name, ids = jobs.get_nowait()
            except queue.Empty: return
            while True:
                free = [a for a in accounts[k % len(accounts):] + accounts[:k % len(accounts)] if a["name"] not in spent]
                if not free:
                    print(f"{name}: no login has credit left", flush=True); return
                todo = ids if note else [i for i in ids if i not in good(ids)]
                if not todo: break
                a = free[0]
                before = {i: body(i).stat().st_mtime for i in todo if body(i).exists()}
                print(f"{name}: {len(todo)} slides on {a['name']}", flush=True)
                rc, tokens, limit = launch(f"p6-astra-{name}", pack(name, todo, note), a, images or [HTML / f'shots/{i}.png' for i in todo if note and (HTML / f'shots/{i}.png').exists()])
                made = [i for i in good(todo) if body(i).stat().st_mtime != before.get(i)]
                record(batch=name, model=MODEL, login=a["name"], asked=len(todo), made=len(made), tokens=tokens, result="limit reached" if limit else f"rc={rc}")
                print(f"{name}: {len(made)} of {len(todo)} done, {tokens} tokens, {'LIMIT' if limit else 'rc=' + str(rc)}", flush=True)
                with lock: notes()
                if limit: spent.add(a["name"]); continue
                break
    threads = [threading.Thread(target=lane, args=(k,)) for k in range(lanes)]
    for t in threads: t.start(); time.sleep(3)
    for t in threads: t.join()
    if len(spent) == len(accounts): print("ALL LOGINS EMPTY. Add a login, then run the same command again."); sys.exit(75)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("status", "run", "redo", "pack"))
    p.add_argument("what", nargs="*")
    p.add_argument("--lanes", type=int, default=2)
    p.add_argument("--note", type=Path)
    p.add_argument("--image", nargs="*", default=[])
    a = p.parse_args()
    ok, plan = notes()
    if a.command == "status":
        print((HTML / "PROGRESS.md").read_text(encoding="utf-8"))
    elif a.command == "pack":
        print(pack(a.what[0], plan[a.what[0]]))
    elif a.command == "redo":
        jobs, stamp = queue.Queue(), f"{datetime.datetime.now():%H%M}"
        for k in range(0, len(a.what), 4 if len(a.what) % 3 else 3):
            jobs.put((f"redo-{stamp}-{k}", a.what[k:k + (4 if len(a.what) % 3 else 3)]))
        work(jobs, a.lanes, a.note.read_text(encoding="utf-8") if a.note else "Look at the pictures and improve what is weak.", a.image)
    else:
        wanted = list(plan) if a.what == ["all"] else [n for n in plan if n in a.what or n.split("-")[0] in a.what]
        if not all(w.startswith("pilot") for w in wanted) and not set(PILOT) <= ok: raise SystemExit("pilot first")
        jobs = queue.Queue()
        for name in wanted:
            if set(plan[name]) - ok: jobs.put((name, plan[name]))
        work(jobs, a.lanes)
    notes()


if __name__ == "__main__":
    main()
