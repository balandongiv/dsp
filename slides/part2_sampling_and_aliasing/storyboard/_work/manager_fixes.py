"""Manager's corrections of the Codex draft, Part 2. Run once; every old text must be found exactly once in its field."""
import json, shutil
from pathlib import Path
here = Path(__file__).parent; path = here.parent / "draft.json"
if not (here / "draft_codex.json").exists(): shutil.copy(path, here / "draft_codex.json")
d = json.loads((here / "draft_codex.json").read_text(encoding="utf8")); S = {s["id"]: s for s in d["slides"]}
def fix(sid, field, old, new):
    v = S[sid][field]; items = [v] if isinstance(v, str) else v
    hits = [i for i, x in enumerate(items) if old in x]; assert len(hits) == 1, (sid, field, old, len(hits))
    items[hits[0]] = items[hits[0]].replace(old, new); S[sid][field] = items[0] if isinstance(v, str) else items
# Deck values: 0.62 hum + 0.38 rattle (js/app.js), not 0.38 of the hum
fix("motor-goal","visual","Hum unit amplitude, rattle at 0.38, then their sum","Hum with amplitude 0.62, rattle with amplitude 0.38, then their sum (at most 1)")
fix("motor-goal","data","0.38 times hum amplitude as specified in the brief","amplitudes 0.62 and 0.38 as in the deck")
fix("motor-filter","data","1,800 Hz rattle at 0.38 times hum amplitude","amplitude 0.62, and 1,800 Hz rattle, amplitude 0.38, as in the deck")
# dB is not known to the students
fix("motor-filter","controls","Rattle attenuation 0–40 dB, start 0.","Rattle that passes the filter 100–1 % (the deck's 0–40 dB), start 100 %.")
fix("motor-filter","animation","Slide the rattle attenuation upward","Slide the passing rattle down from 100 % towards 1 %")
# -30 degrees per frame at 24, +33 degrees at 240: forward, not smaller
fix("wagon-wheel","animation","show the smaller forward displacements","show forward steps of 33° per frame at 240 instead of 30° backwards at 24,")
# The report speaks of the weapons control computer and of no ADC
fix("opening-patriot","talk","The loss of precision happened inside the guidance computation. The measurement converter was separate from this failure.","The report describes lost precision inside the weapons control computer. It names no fault of an ADC.")
# The battery figure comes from other work; the source does not say that it was a bird tag
fix("bird-tag-why","headline",S["bird-tag-why"]["headline"],"Why learn energy budgets? Fewer readings can make a battery last longer.")
fix("bird-tag-why","text","at 25 values/s the battery lasted","in earlier work, at 25 values/s, the battery lasted")
fix("bird-tag-why","visual","Draw a bird-tag icon","Draw a motion-tag icon")
fix("bird-tag-why","talk","The battery result is cited by the paper from earlier work.","The paper is about bird tags, but it cites the battery result from earlier work by others.")
fix("phone-why","text","found different maximum motion rates","found different highest rates of the motion sensor")
fix("bearing-why","headline",S["bearing-why"]["headline"],"Why learn high-frequency monitoring? A bearing fault showed best above 30 kHz.")
fix("data-rate","headline",S["data-rate"]["headline"],"Data rate is how many bits a device produces each second.")
fix("robot-why","talk","using a 1 kHz motion-sensor stream","whose sensors are read 1,000 times per second")
fix("resampling","visual","draw 1 Hz and 2 Hz readings","draw rows of 1 and 2 readings per second")
path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf8")
m = here.parent / "deck_map.json"; t = m.read_text(encoding="utf8")
old = "The brief specifies rattle amplitude as 0.38 times hum. The old JavaScript used weights 0.62 and 0.38 in the sum."
if old in t: m.write_text(t.replace(old, "The deck's amplitudes 0.62 and 0.38 are kept."), encoding="utf8")
