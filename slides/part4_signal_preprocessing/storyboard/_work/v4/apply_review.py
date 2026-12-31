"""Merge Astra's row review into draft.json. Declined and adapted rows are listed with the reason."""
import json
from pathlib import Path
W = Path("slides/part4_signal_preprocessing/storyboard")
b = json.loads((W / "_work/v4/draft_before_review.json").read_text(encoding="utf8"))
S = {s["id"]: s for s in b["slides"]}
DECLINED = {
    "preprocessing-organisation": "The lecturer asked for the five common steps by name (commn.md). The new wording drops resampling, scaling and artifact separation.",
    "describe-record": "The lecturer's outline slides carry a take-home statement, not questions.",
}
# own changes on top of, or instead of, Astra's row: id -> (reason, fields)
OWN = {
    "preprocessing-cleanup": ("Took the definition as headline. Kept the names of the steps, because the lecturer asked for this overview.",
        {"text": ["Denoise and filter (Part 7). Remove offset and drift. Handle gaps and outliers."]}),
    "power-ratio": ("Took the grey samples that produce 0.02. Kept a line that says how to read a large value.",
        {"text": ["Noise power = 0.02.", "Signal-to-noise ratio = signal power ÷ noise power = 2 ÷ 0.02 = 100.", "Larger means clearer."]}),
    "straight-fill": ("Took the moving neighbour and matched the picture to its new starting state.",
        {"visual": "Axes 0–4 s and 0–10 mm/s. On arrival the known dots stand at (0, 2) and (2, 10), as on the fill slides. The second dot then moves to (4, 10). The target stays at t = 1 s."}),
    "detrend": ("Took the independent check at 16 h and matched the picture.",
        {"visual": "Stack matched 0–24 h, 20–31 °C room charts. Use an amber logger line, a green corrected line and black reference checks at 0 and 20 h. The check at 16 h stays hidden until the last step."}),
    "ozone-flag": ("Astra accepted the row. The slide never said what the readings turned out to be, so I added it.",
        {"text": ["NASA flagged Antarctic ozone below 180 Dobson units as doubtful. The low values were the ozone hole."],
         "talk": ["The flag was a mark of doubt. The team could still see the values.", "A ground station reported about 300 Dobson units, which cast doubt on the satellite.",
                  "Other researchers announced the ozone hole in 1985. The low readings had been real.", "The map shows the idea of a pattern, not the historical data. Keep this case in mind for our own peak."]}),
    "preprocessing": ("Astra accepted the row. The cover keeps only the lecture title, so the question is spoken.",
        {"text": [], "talk": ["Would you erase this peak?"] + S["preprocessing"]["talk"]}),
    "repeat-trials": ("Astra accepted the row. Adjusted to its new reading order on the random-error slide.",
        {"visual": S["repeat-trials"]["visual"].replace("8, 10, 12 and", "12, 8, 10 and")}),
    "squared-departures": ("Took the sorted order and visible signs. Shortened by 1 minute because the slide before already introduces the squares.",
        {"minutes": 2, "animation": [
            "Keep the eight sorted columns and the dashed mean line at 5 visible, with two empty rows of tiles below.",
            "Lower the signed differences −3, −1, −1, −1, 0, 0, 2 and 4 into their slots, one under each column. Keep every sign in view.",
            "Grow a square from each distance, so −3 becomes nine cells and 4 becomes sixteen. Leave an empty outline for each zero.",
            "Bracket the 16 cells of the last reading, then all 32 cells, to show that one reading supplies half of the total."]}),
    "eight-reading-goal": ("Took the questions on screen. Shortened by 1 minute, it is a summary.", {"minutes": 2, "labels": ["Example"], "kind": "method"}),
    "quartiles": ("Took the wording for tied values. Added 1 minute, this is the most abstract step.", {"minutes": 3.5}),
    "local-median": ("Took the split into scaled spread and cutoff. Added 1 minute for the two factors.", {"minutes": 3.5}),
}
review = []
for n in range(8):
    for e in json.loads((W / f"review_v4/topic_{n}.json").read_text(encoding="utf8")):
        i, row = e["slide"], e.get("new_row") or {}
        if i in DECLINED:
            decision, reason = "Declined", DECLINED[i]
        else:
            if e["verdict"] == "revise":
                S[i].update({k: v for k, v in row.items() if k in S[i] and k not in ("id", "topic", "kind", "concept", "minutes")})
            decision, reason = ("Accepted", "Applied as proposed." if e["verdict"] == "revise" else "Row stays.")
            if i in OWN:
                reason, fields = OWN[i]
                S[i].update(fields)
                decision = "Adapted"
        marks = {k: v for k, v in e["philosophy"].items() if v != "n/a"}
        names = {"P1": "animation first", "P2": "definition", "P3": "basic maths", "P4": "useful words", "P5": "real use", "P6": "place in story"}
        weak = [f"{names[k]}: {v}" for k, v in marks.items() if v != "yes"]
        review.append({"slide": i, "verdict": e["verdict"], "philosophy": "; ".join(weak) or "yes", "feedback": f"{e['feedback']}\nStudents learn: {e['student_learns']}",
                       "decision": decision, "reason": reason})
order = {s["id"]: k for k, s in enumerate(b["slides"])}
b["review"] = sorted(review, key=lambda x: order[x["slide"]])
for t in b["terms"]:
    if t["term"] == "random error":
        t["example"] = "Readings 12, 8 and 10 against 10 mm/s give errors +2, −2 and 0 mm/s."
    if t["term"] == "quartile":
        t["meaning"] = "One of the three values at the quarter positions of the sorted readings."
    if t["term"] == "SNR":
        t["meaning"] = "Says how strong the wanted signal is beside the noise. 0 dB means equal power, 20 dB means 100 times the noise power."
for c in b["plan_changes"]:
    if "24, 34, 28, 30" in c["proposed"]:
        c["proposed"] = c["proposed"].replace("24, 34, 28, 30", "22, 34, 28, 32")
(W / "draft.json").write_text(json.dumps(b, ensure_ascii=False, indent=2), encoding="utf8")
