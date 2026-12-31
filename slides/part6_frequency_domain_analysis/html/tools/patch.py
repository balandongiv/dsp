"""Small repairs in finished picture slides: patch(id, file, [(old, new)]) and place(id, p1={...})."""
import json
from pathlib import Path
J = Path(__file__).resolve().parents[1] / "scenes/jobs"
def patch(i, f, pairs):
    p = J / i / "out" / f; t = p.read_text("utf-8")
    for a, b in pairs:
        assert t.count(a) == 1, (i, t.count(a), a); t = t.replace(a, b)
    p.write_text(t, "utf-8")
def place(i, **k):
    p = J / i / "out/layout.json"; d = json.loads(p.read_text("utf-8"))
    for a, b in k.items(): d[a].update(b)
    p.write_text(json.dumps(d, indent=1), "utf-8")
