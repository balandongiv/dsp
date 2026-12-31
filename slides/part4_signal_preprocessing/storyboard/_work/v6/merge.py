"""Try the revision: draft_v5.json + revision_v6/topic_N.json -> _work/v6/candidate.json, then the storyboard check.
   python merge.py [topic numbers]   shows only errors of rows in those topics"""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W.parents[2] / ".claude/skills/lecture-storyboard/scripts"))
import storyboard as sb
board = json.loads((W / "_work/draft_v5.json").read_text(encoding="utf8"))
S = {s["id"]: s for s in board["slides"]}
seen = []
for f in sorted((W / "revision_v6").glob("topic_*.json")):
    for e in json.loads(f.read_text(encoding="utf8")):
        S[e["slide"]].update(e["new_row"]); seen.append(e["slide"])
(W / "_work/v6/candidate.json").write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf8")
items, minutes = sb.lesson_plan(W.parent)
errors, _ = sb.check(board, json.loads((W / "evidence.json").read_text(encoding="utf8")), items, minutes, None, json.loads((W / "terms.json").read_text(encoding="utf8")))
topics = {int(a) for a in sys.argv[1:]}
rows = {s["id"] for s in board["slides"] if not topics or s["topic"] in topics}
shown = [x for x in errors if x.split(":")[0] in rows or x.split(":")[0] not in S]
print("\n".join(shown)); print(len(shown), "errors;", len(seen), "rows given;", len(seen) - len(set(seen)), "twice")
