"""Merge Astra's critique of wording and animation into v4. Run once from the repository root; not after the lecturer has edited v5."""
import json
from pathlib import Path
W = Path("slides/part4_signal_preprocessing/storyboard")
b = json.loads((W / "_work/draft_v4.json").read_text(encoding="utf8"))
S = {s["id"]: s for s in b["slides"]}
DECLINED = {"route": "The road map lists seven topics. 'Describe a record' and 'Applications' are not steps for changing a reading, so 'seven steps' would be wrong."}
# id -> (reason, fields on top of Astra's)
OWN = {
    "angle-offset": ("Kept 'replacement sensor'. The added sentence only repeated the headline, so I put the honest limit there instead.",
        {"text": ["Investigators found a 21° misalignment in a replacement sensor on Lion Air flight 610. It was one of several factors in the accident."]}),
    "ozone-flag": ("Our source does not say that nearby low values revealed the hole. It says a ground station cast doubt and that others announced the hole in 1985.",
        {"text": ["NASA flagged Antarctic ozone readings below 180 Dobson units (DU) as doubtful. A ground station also disagreed with them. In 1985 other researchers announced the ozone hole. The low readings were real."]}),
    "describe-record": ("Took the clearer wording. Kept 'smallest and largest', because 'extremes' is not defined yet.",
        {"text": ["The smallest and largest readings show the range.", "The mean gives an equal share. The median gives the sorted middle.", "SD measures spread."]}),
    "power-ratio": ("Took the reason (a tenth of the height, a hundredth of the power). Kept where 0.02 comes from.",
        {"text": ["Signal-to-noise ratio (SNR) = signal power ÷ noise power.", "The noise samples are one tenth as tall. Squaring makes their power one hundredth as large: 2 ÷ 100 = 0.02.", "SNR = 2 ÷ 0.02 = 100. The signal has 100 times the noise power."]}),
    "decibel-ladder": ("Took the explanation of the logarithm. Kept what 20 dB means.",
        {"text": ["SNR in dB = 10 log₁₀(power ratio).", "log₁₀ asks which power of ten gives the ratio. 10² = 100, so log₁₀ 100 = 2 and 10 × 2 = 20 dB.", "20 dB means 100 times the noise power."]}),
    "motor-trace": ("Near 0 dB the powers are about equal, not exactly.",
        {"text": ["The motor signal stays the same. At 25.2 dB its cycles stand out. Near 0 dB the noise has about as much power as the signal, so the cycles are harder to see."]}),
    "unobserved-slot": ("Took the text. The headline must still show the term 'missing data' that this slide defines.",
        {"headline": "Missing data: we expected a reading, but none was recorded."}),
    "noon-gap": ("Took the origin of the estimate. 'Missed 1.55 °C of warming' could be read as the whole warming.",
        {"text": ["A straight line between the 08:00 and 16:00 readings gives 25.40 °C at noon. The hidden noon reading was 26.95 °C. The estimate is about 1.55 °C too low."]}),
    "detrend": ("Took the text. The sentence about the separate check appears only when the check is uncovered.",
        {"animation": S["detrend"]["animation"][:-1] + ["Uncover the independent 16 h reference cross at the corrected point, together with the last sentence. Keep the daily arc visible."]}),
}
review = []
for n in range(8):
    for e in json.loads((W / f"critique_v4/topic_{n}.json").read_text(encoding="utf8")):
        i, new = e["slide"], e["new_row"] or {}
        if i in DECLINED:
            decision, reason = "Declined", DECLINED[i]
        elif new:
            S[i].update(new)
            decision, reason = "Accepted", "Applied as proposed: " + ", ".join(new) + "."
            if i in OWN:
                decision, reason = "Adapted", OWN[i][0]
                S[i].update(OWN[i][1])
        else:
            decision, reason = "Kept", "No change."
        parts = [f"{k}: {e[k + '_critique']}" for k in ("wording", "animation") if e[k + "_critique"]]
        review.append({"slide": i, "verdict": "improve" if new else "keep", "decision": decision, "reason": reason, "feedback": "\n".join(parts),
                       "philosophy": f"wording: {e['wording']}; animation: {e['animation']}; gain for the student {e['gain']} of 3"})
assert [len(review), len({r['slide'] for r in review})] == [91, 91]
b["review"] = review
(W / "draft.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf8")
from collections import Counter
print(Counter(r["decision"] for r in review))
