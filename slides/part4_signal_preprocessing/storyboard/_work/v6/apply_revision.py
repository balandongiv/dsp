"""v5 + Astra's revision + Claude's corrections -> draft.json. Run once from the repository root; not after the lecturer has edited v6."""
import json
from collections import Counter
from pathlib import Path
W = Path("slides/part4_signal_preprocessing/storyboard")
b = json.loads((W / "_work/draft_v5.json").read_text(encoding="utf8"))
S = {s["id"]: s for s in b["slides"]}
OWN = {  # id -> (reason, {field: value} or {("text", line): value})
    "unobserved-slot": ("'Recording zero would add a measurement' is hard to understand and hides the warning.",
        {"remember": "A missing reading has an expected time but no value. Never write zero for it: zero is a measurement."}),
    "straight-fill": ("Used the sentence the lecturer approved.",
        {"remember": "Interpolation assumes a straight line between neighbours. The longer the gap, the riskier the guess."}),
    "threshold": ("Said with the example instead of 'strict greater-than rule excludes equality'.",
        {"remember": "A threshold rule must say what happens at the limit. The rule x > 8 does not flag exactly 8."}),
    "quartile-fences": ("Gives the reason to use the fences and the contrast with the z-score.",
        {"remember": "One extreme reading does not move the quartiles, so it cannot hide from the IQR fences."}),
    "power-ratio": ("Restored the reason that was lost when the text was shortened.",
        {("text", 1): "Noise one tenth as tall has one hundredth of the power: 2 ÷ 100 = 0.02."}),
    "motor-trace": ("Near 0 dB the powers are about equal, not exactly.", {("text", 2): "Near 0 dB the powers are about equal."}),
}
done = {}
for n in range(8):
    for e in json.loads((W / f"revision_v6/topic_{n}.json").read_text(encoding="utf8")):
        S[e["slide"]].update(e["new_row"]); done[e["slide"]] = e
for i, (_, fields) in OWN.items():
    for key, value in fields.items():
        if isinstance(key, tuple):
            S[i][key[0]][key[1]] = value
        else:
            S[i][key] = value
review = []
for s in b["slides"]:
    e = done.get(s["id"])
    review.append({"slide": s["id"], "philosophy": "", "verdict": "unchanged" if not e else "new scene" if e["new_scene"] else "revised",
        "feedback": (e["why"] if e and e["why"] else "Text timed with the steps" + (", revision line added." if s.get("remember") else ".") if e else ""),
        "decision": "Kept" if not e else "Adapted" if s["id"] in OWN else "Accepted", "reason": OWN[s["id"]][0] if s["id"] in OWN else ""})
b["review"] = review
(W / "draft.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf8")
print(Counter(r["decision"] for r in review), Counter(r["verdict"] for r in review))
