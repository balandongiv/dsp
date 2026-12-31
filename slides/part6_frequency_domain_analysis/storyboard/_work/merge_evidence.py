"""evidence_a (Codex, 6.1 to 6.3) + evidence_b (manager) + kept entries of the first run -> evidence.json. Keeps my checks from checks_a.json."""
import json
from pathlib import Path
H=Path(__file__).parent; L=lambda n: json.loads((H/n).read_text(encoding="utf-8"))
first=H/"evidence_first_run.json"
if not first.exists(): first.write_text((H.parent/"evidence.json").read_text(encoding="utf-8"),encoding="utf-8")
keep=[e for e in L("evidence_first_run.json") if e["id"] in("E2","E6","E7")]
b=L("evidence_b.json"); a=L("evidence_a.json")
ch=L("checks_a.json") if (H/"checks_a.json").exists() else {}
out=sorted(keep+a+b,key=lambda e:int(e["id"][1:]))
for e in out: e.update(ch.get(e["id"],{}))
out=[e for e in out if e.get("checked")!="drop"]
assert len({e["id"] for e in out})==len(out)
(H.parent/"evidence.json").write_text(json.dumps(out,indent=1,ensure_ascii=False),encoding="utf-8"); print(len(out))
