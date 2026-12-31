"""List rows without a 'Moves:' sentence, steps that name no movement, and thin why or definition slides."""
import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
S = json.loads((Path(__file__).parents[1] / "draft.json").read_text(encoding="utf-8"))["slides"]
VERB = re.compile(r"\b(turn|rotat|spin|roll|run|slid|slide|swing|swung|beat|flap|travel|scroll|grow|shrink|rise|rising|fall|fell|drop|climb|sweep|swept|draw|drew|move|moving|glid|oscillat|vibrat|twist|bend|pulse|wave|fly|flies|flow|stream|spread|squeez|collaps|speed|slow|bounc|ripple|shak|march|advance|circle|orbit|pour|fade|stretch|multipl|stack|fill|enter|leav|pass|push|ring|decay|widen|narrow|merge|split|drift|shift|lift|lower|sink|settle|tick|return|creep|stream|shuttle|pop|sway|jump)", re.I)
bad = 0
for n, s in enumerate(S, 1):
    if s["kind"] in ("cover", "roadmap", "outline"): continue
    why = []
    if "Moves:" not in s["visual"]: why.append("no 'Moves:'")
    why += [f"step {i} names no movement" for i, a in enumerate(s["animation"], 1) if not VERB.search(a)]
    words = len(" ".join([s["headline"], *s["text"], *s["labels"], s.get("remember", "")]).split())
    if s["kind"] == "why" and len(s["text"]) < 2: why.append("one line only, question not answered")
    if s["kind"] == "definition" and words < 36: why.append(f"thin definition, {words} words")
    if why: bad += 1; print(n, s["id"], "|", "; ".join(why))
print(bad, "rows")
