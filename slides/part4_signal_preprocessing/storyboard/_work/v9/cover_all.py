"""v8 -> v9: every lesson-plan item gets its own slide, 4.2 its own topic, applications use documented cases.
Run once from the repository root; not after the lecturer has edited v9."""
import json
from pathlib import Path
W = Path("slides/part4_signal_preprocessing/storyboard"); K = W / "_work"
b, v6 = (json.loads((K / f).read_text(encoding="utf8")) for f in ("draft_v8.json", "draft_v6.json"))
ev = json.loads((K / "evidence_v8.json").read_text(encoding="utf8"))
need = json.loads((K / "terms_v8.json").read_text(encoding="utf8"))
S = {s["id"]: s for s in b["slides"]}
def new(id, topic, kind, headline, text, labels, remember, visual, animation, talk, refs, why, concept="", stage="Understand", format="S", minutes=1.5, data="illustration", evidence=()):
    s = dict(id=id, topic=topic, kind=kind, concept=concept, stage=stage, format=format, minutes=minutes, headline=headline, text=text, labels=labels, visual=visual, animation=animation,
             controls="", data=data, rationale=why, talk=talk, plan_refs=refs, evidence=list(evidence), remember=remember)
    S[id] = s
    return id
ev += [
 dict(id="E15", claim="Schiaparelli Mars lander, 19 October 2016: unexpected high rotation rates briefly saturated the Inertial Measurement Unit (IMU), beyond its expected measurement range. The software made a large attitude error and calculated that the lander was below ground level. Parachute released early, thrusters fired only 3 s, crash.",
  role="for", who="European Space Agency (ESA), on the Schiaparelli Inquiry Board report", source="Schiaparelli landing investigation completed", year=2017, type="investigation report",
  url="https://www.esa.int/Newsroom/Schiaparelli_landing_investigation_completed", quote="This resulted in a brief ‘saturation’ – where the expected measurement range is exceeded – of the Inertial Measurement Unit",
  slide_idea="The rate hits the range limit and the calculated height falls below zero.", checked="yes",
  check_note="ESA page on the final report read, with ESA's 23 Nov 2016 page (saturation about one second, real altitude about 3.7 km at release). The full board report was not opened."),
 dict(id="E16", claim="Mars Climate Orbiter, 1999: a ground software file gave thruster impulse in pound-force seconds instead of newton seconds. The effect of the firings was underestimated by a factor of 4.45. At arrival the trajectory was about 170 km lower than planned and the spacecraft was lost.",
  role="for", who="NASA, Mars Climate Orbiter Mishap Investigation Board", source="Phase I Report, 10 November 1999", year=1999, type="investigation report",
  url="https://llis.nasa.gov/llis_lib/pdf/1009464main1_0641-mr.pdf", quote="the root cause for the loss of the MCO spacecraft was the failure to use metric units in the coding of a ground software file",
  slide_idea="The same push written in two units.", checked="yes", check_note="Report opened and read: root cause PDF page 7 (printed 6-7), factor 4.45 PDF pages 14, 16 and 17. The board lists further contributing causes."),
]
for e in ev:
    if e["id"] == "E11": e["check_note"] += " Equation 10 of the paper: PM2.5 = 0.524 x PAcf_1 - 0.0862 x RH + 5.75, RH in percent."

# ---- opening: remark that links each case to the lesson plan
S["false-spikes"]["text"] = ["Qantas flight 72, 2008: sensor 1 jumped from 2.1° to 50.6° and back.",
  "The computers averaged two sensors, (50.6 + 2.3) ÷ 2 ≈ 26°, and pitched the nose down. At least 119 people were injured.", "Report: spikes. Missing: outlier rejection (4.2, 4.4)."]
S["unchecked-offset"]["text"][2] = "Report: calibration error, not detected. Missing: offset check (4.1, 4.5)."
S["smoke-map"]["text"][1:] = ["A correction cut the typical error from 8 to 3 µg/m³.", "Paper: bias, a systematic error. Missing in the raw data: calibration (4.1, 4.5)."]
S["ai-needs-checked-data"]["text"][2] = "Paper: sensor drift. Missing: drift compensation (4.2, 4.5). The authors then combined classifiers trained at different times."
S["ozone-flag"]["text"][2] = "The low values were real: the ozone hole. Missing: reference check (4.4)."
S["false-spikes"]["plan_refs"] = ["4.2.4", "4.4.1", "4.4.5", "LO3"]
S["unchecked-offset"]["plan_refs"] = ["4.5.6", "4.1.4", "4.5.1", "LO3"]
S["smoke-map"]["plan_refs"] = ["4.1.4", "4.5.6", "4.6.3"]
S["ai-needs-checked-data"]["plan_refs"] = ["4.2.5", "4.5.2", "LO3"]
S["ozone-flag"]["plan_refs"] = ["4.4.5", "4.4.1", "4.2.3"]

# ---- 4.1 gaps
new("error-sources", 2, "method", "Errors can enter at every step from the machine to the file.",
  ["Sensor: wrong zero, limited range.", "Mounting and cable: loose contact, interference.", "Converter and storage: rounding, lost or repeated rows."],
  ["Illustration", "Sensor", "Cable", "Converter", "File"], "To find an error, follow the signal path. Each part leaves its own kind of trace.",
  "A signal path from left to right: motor, sensor, cable, converter, file. A small blue wave travels along it. An empty strip under each part.",
  ["Send the clean blue wave along the whole path and let it arrive unchanged in the file.", "Send it again. The sensor lifts the wave by a fixed step and cuts its top. Leave this shape in the strip below the sensor. [Text 1]",
   "At the cable, one contact opens and adds a spike and a ripple. Leave this shape in the strip below the cable. [Text 2]", "At the converter the wave becomes steps. In the file one row is copied and one is lost. Keep all strips visible. [Text 3] [Remember]"],
  ["Every problem of this lecture has a place where it is born.", "Rounding is the topic of quantisation in an earlier part.", "The Lion Air error sat in the sensor. The Qantas spikes came from the unit that processes the sensor data."],
  ["4.1.1"], "Gives students a map of causes before they learn to measure quality.")
new("reliable-record", 2, "definition", "A record is reliable when we have reasons to trust it.",
  ["Is it complete? 18 valid of 20 expected readings = 18 ÷ 20 = 90%.", "Does it repeat under the same conditions?", "Does it agree with a reference?"],
  ["Example", "Complete", "Repeatable", "Agrees"], "Reliability needs three checks: completeness, repeatability and agreement with a reference. One good result is not enough.",
  "Three gauges in a row over one record of 20 slots. 18 slots are filled blue, 2 are hollow. Beside them two repeated traces and a black reference mark.",
  ["Fill the 20 slots one after another. Two of them stay hollow. The first gauge rises to 90%. [Text 1]", "Lay a second run of the same test over the first. The second gauge rises as the two traces cover each other. [Text 2]",
   "Slide the black reference beside both traces. They lie together but above it, so the third gauge stays low. [Text 3]", "Join the three gauges with a bracket. The lowest gauge decides, so the record is not yet reliable. [Remember]"],
  ["We now know accuracy and precision. Reliability asks for both, and for a complete record.", "The 90% here only says how much is present, not how good it is.", "How much is enough depends on the decision."],
  ["4.1.3"], "The lesson plan names reliability and no slide said what it is.", concept="target-errors", format="G", data="synthetic: 20 slots, 2 empty; schematic traces")
S["quality"]["text"] = ["Errors can enter anywhere on the signal path.", "Compare readings with a reference and repeat the test.", "SNR compares the signal with the noise."]

# ---- 4.2 as its own topic
new("common-problems", 3, "outline", "Spot common problems", ["Look for copies, codes, uneven times and capped peaks.", "Gaps, outliers and drift each get their own topic next."], [], "",
  "Third road-map card in blue with a time strip that holds a copied row, a code, an uneven step and a flat top.", ["Bring the time strip forward from the topic card and light its four marks one after another."],
  ["These problems can be seen in the raw record, before any calculation.", "We learn to name them first, then to repair them."], ["4.2"], "Lesson-plan section 4.2 gets its own place in the lecture.", minutes=1)
new("gate-register", 3, "analogy", "A gate register can hold strange lines.", [], ["Written twice", "Unreadable", "Uneven times"],
  "Records have such lines too: copies, impossible entries and uneven times. Read the raw list before you count.",
  "An open visitor book at a factory gate with six handwritten lines: time and name. A guard's pencil lies beside it. A counter shows the number of visitors.",
  ["The guard writes line by line and the counter rises with each line up to six.", "Two lines show the same visitor at the same time. A bracket joins them and the counter drops by one.", "One line is only a scribble. It gets an amber mark and leaves the count as well.",
   "Move the lines apart to their true times on a clock rail. The spaces between them are uneven. Keep the book beside it. [Remember]"],
  ["Counting lines is not counting visitors.", "The guard did not lie. The book is just not clean.", "The analogy ends here: a sensor cannot tell us afterwards what it meant."], ["4.2.2", "4.2.3", "4.2.7"],
  "Line stands for a stored reading, scribble for an invalid code, clock rail for the time axis.", concept="record-faults", format="M")
new("duplicate-reading", 3, "definition", "A duplicate is one measurement stored more than once.",
  ["2, 4, 9 mm/s has mean 15 ÷ 3 = 5.", "With 9 stored twice: 24 ÷ 4 = 6.", "Same time and same value: keep one row."],
  ["Example", "Copied row", "Time (ms)"], "A copy gives one reading double weight. Equal values at different times are not duplicates.",
  "A table with rows 0, 2, 4, 4 ms and values 2, 4, 9, 9 mm/s. Beside it a balance beam with one block per row and a mean pointer.",
  ["Place the blocks 2, 4 and 9 on the beam. The mean pointer settles at 5. [Text 1]", "The row at 4 ms copies itself. A second block 9 lands on the first and the pointer moves to 6. [Text 2]",
   "Compare time and value of the two rows with a bracket. Move the copy into a tray and let the pointer return to 5. [Text 3] [Remember]"],
  ["Copies often come from a message that is sent again.", "Two rows with the same time but different values need a question to the source, not a quick deletion.", "Note how many copies were removed."], ["4.2.2"],
  "Duplicates were only named so far. The small sum shows the harm.", concept="record-faults", data="synthetic: three readings and one copy")
new("invalid-reading", 3, "definition", "An invalid reading cannot be a real measurement.",
  ["Some loggers store −999 when a sensor fails.", "Mean of 2, 4, 9, −999: −984 ÷ 4 = −246 mm/s.", "Mark it as missing: 15 ÷ 3 = 5 mm/s."],
  ["Example", "Error code", "Sensor range 0–50"], "Check the allowed range first. Turn error codes into gaps, never into numbers.",
  "A vertical ruler for a speed sensor with a green band from 0 to 50 mm/s. Four value cards wait at the left: 2, 4, 9 and −999. A mean display at the right.",
  ["Drop the cards 2, 4 and 9 into the green band. The fourth card falls far below it. [Text 1]", "The mean display takes in all four cards and jumps to −246, a speed this sensor cannot give. [Text 2]",
   "Lift the −999 card out and leave a hollow slot. The display returns to 5. Keep the hollow slot visible. [Text 3] [Remember]"],
  ["The logger's manual says which codes it uses.", "A value outside the sensor range is invalid even when it looks like a normal number.", "The South Pole ozone data of the opening were invalid too: wrong channels had been read."], ["4.2.3"],
  "Shows why an error code must be found before the first calculation.", concept="record-faults", format="V", data="synthetic: three readings and the code −999")
new("irregular-interval", 3, "definition", "Irregular sampling means unequal time steps.",
  ["Interval = this time − previous time.", "Times 0, 2, 4, 7, 8 ms give intervals 2, 2, 3, 1 ms.", "The planned interval is 2 ms."],
  ["Example", "Planned times", "Recorded times"], "Look at the time stamps, not only the values. A plot against row number hides uneven steps.",
  "Two rails from 0 to 8 ms. Upper rail: planned ticks every 2 ms. Lower rail: recorded dots at 0, 2, 4, 7 and 8 ms. A second small plot uses the row number.",
  ["Stretch a bracket between two neighbouring dots and write its length below. [Text 1]", "Walk the bracket along the lower rail. It opens to 2, 2, 3 and 1 ms. [Text 2]",
   "Lower the planned ticks onto the dots. The fourth dot stands 1 ms late. [Text 3]", "Copy the dots into the plot against row number. All steps look equal there. Keep both plots. [Remember]"],
  ["The Fourier methods in later parts expect equal steps.", "A lost row also makes a long interval.", "In the next topic we place such samples on a regular time grid."], ["4.2.7"],
  "Irregular sampling was repaired later but never defined.", concept="record-faults", format="H", data="synthetic: five time stamps")
for i in ("ceiling-stamp", "saturation", "range-test", "fault-hunt"): S[i]["topic"] = 3
S["fault-hunt"]["plan_refs"] = ["4.1.6"] + [r for r in S["fault-hunt"]["plan_refs"] if r not in ("4.1.6", "4.1.3", "4.1.1")]
S["saturation"]["talk"].append("A Mars lander met this limit. We come back to it in the applications.")

# ---- 4.5 and 4.6 gaps
new("baseline-level", 5, "definition", "The baseline is the level a signal starts from.",
  ["Baseline = reading when nothing happens.", "Corrected = reading − baseline.", "Sensor at rest: 2 mm/s. 7 − 2 = 5 mm/s."],
  ["Example", "At rest", "Running"], "Baseline subtraction removes the level at rest. Measure that level first, do not guess it.",
  "A trace on 0–8 mm/s: flat at 2 while the machine rests, then flat at 7 while it runs. A dashed baseline at 2 across the whole width.",
  ["Draw the flat part while the machine rests and extend it as a dashed line across the plot. [Text 1]", "Start the machine. The trace rises to 7. A bracket opens from the dashed line to the trace. [Text 2]",
   "Slide the whole trace down until the dashed line lies on zero. The bracket keeps its length and reads 5. [Text 3] [Remember]"],
  ["Rest means that we know the true speed is zero.", "A constant error is the simplest baseline. The next slides treat it.", "A baseline can also move slowly. Then we call it drift."], ["4.5.3"],
  "Baseline subtraction is in the lesson plan and the word baseline was never defined.", concept="fixed-baseline", format="H", data="synthetic: rest level 2, running level 7 mm/s")
S["trend-subtraction"]["text"][0] = "Assume linear drift: 1 °C at the start, 0.10 °C more each hour."
S["curvature"]["headline"] = "Nonlinear drift curves, so a straight correction misses it."
new("orbiter-units", 6, "apply", "A forgotten unit conversion cost a Mars orbiter.",
  ["Mars Climate Orbiter, 1999: one file used pound-force seconds, not newton seconds.", "1 pound-force = 4.45 newtons, so the push was underestimated.", "Report: units. Missing: unit conversion (4.6)."],
  ["Planned path", "Actual path", "Schematic"], "A number without its unit is not a measurement. Check the unit at every handover of data.",
  "Two bars for the same push: a short bar labelled 1, a long bar labelled 4.45. Below, Mars with a planned blue path and a lower amber path, about 170 km apart, not to scale.",
  ["Show one push of the thruster. Two cards describe it, with different numbers. [Text 1]", "Stretch the short bar beside the long one until 4.45 short lengths fill it. [Text 2]", "Let the small errors add up along the way to Mars. The amber path arrives below the blue one. [Text 3] [Remember]"],
  ["The trajectory was about 170 km lower than planned and the spacecraft was lost.", "The board names this as the root cause and lists further contributing causes.", "The calculation was right. Only the unit was wrong."], ["4.6.4", "LO3"],
  "A documented loss caused by the simplest step of this topic.", concept="scale-values", stage="Apply", format="I", minutes=1.25, data="E16: factor 4.45 and about 170 km; bars and paths schematic", evidence=["E16"])
new("choose-scale", 6, "method", "The question decides which scaling method fits.",
  ["Physical meaning: convert units.", "Known limits: min-max.", "Different units or spreads: z-score.", "Stronger or weaker signal: amplitude scaling."],
  ["Example", "Question", "Method"], "Use min-max with trusted limits. One extreme stretches a fitted range and also shifts mean and SD.",
  "Four question cards at the left, four rulers at the right: units, zero to one, SD steps, gain. The eight shared columns stand in the middle.",
  ["Take the first card, 'What is it in m/s?'. The columns keep their height and only the ruler changes. [Text 1]", "Take 'Where between the limits?'. The ruler from 0 to 1 snaps to the two limits. [Text 2]",
   "Take 'How unusual, compared with another sensor?'. The ruler counts SD steps from the mean. [Text 3]", "Take 'Make it larger'. All columns grow by the same factor. Leave each card beside its ruler. [Text 4] [Remember]"],
  ["There is no best method, only a question that it answers.", "For AI, take the limits or mean and SD from the training data and keep them for later data.", "Write the chosen method and its numbers beside the data."], ["4.6.5", "LO2"],
  "Selecting a suitable method is a lesson-plan item and had no slide.", stage="Evaluate", format="G", data="synthetic: the shared eight readings")

# ---- applications: documented cases only
new("air-sensor-case", 7, "apply", "One published equation corrects a low-cost air sensor.",
  ["PM2.5 = 0.524 × raw − 0.0862 × humidity + 5.75.", "Raw 40 µg/m³ at 50% humidity: 20.96 − 4.31 + 5.75 = 22.4 µg/m³.", "Paper: bias. Steps: 4.5, 4.6."],
  ["Example input", "Raw", "Corrected"], "A correction can combine gain and offset. It fits only its own sensor type.",
  "A PM2.5 ruler from 0 to 50 µg/m³ with an amber raw bar at 40. Three gates: gain, humidity, offset. An empty slot for the corrected bar.",
  ["Show the raw bar at 40 and the three gates with their numbers. [Text 1]", "Pass the bar through the gates: it shrinks to 20.96, drops by 4.31 and rises by 5.75. It stops at 22.4. [Text 2]", "Stand the green bar beside the amber one. Under each gate its topic card lights up. [Text 3] [Remember]"],
  ["This is the equation behind the smoke map of the opening.", "The equation is from the paper. The input of 40 and 50% is our example.", "It was fitted against reference monitors in 16 US states."], ["4.7.1", "4.5.6", "4.6.3", "LO2"],
  "A real environmental network that students can recalculate.", stage="Apply", format="V", data="E11 equation 10; input values are an example", evidence=["E11"])
new("mars-lander-case", 7, "apply", "A saturated sensor told a Mars lander it was underground.",
  ["Schiaparelli, 2016: it turned faster than its sensor could measure.", "The calculated height fell below ground, the parachute left early and the lander crashed.", "Inquiry: saturation (4.2)."],
  ["Sensor limit", "Calculated height", "Real height", "Schematic"], "A capped reading spreads its error into later calculations. Flag it first.",
  "Upper strip: rotation rate against time with a limit line. Lower strip: a height ruler with ground at zero, a blue marker for the real height and an amber marker for the calculated height.",
  ["Let the rate rise until it hits the limit line and runs flat for about one second. [Text 1]", "Carry the flat piece into the height calculation. The amber marker sinks below ground while the blue one stays high. The parachute leaves. [Text 2]", "Go back and put a flag on the flat piece. The calculation stops and waits instead of using it. [Text 3] [Remember]"],
  ["In reality the lander was still about 3.7 km high.", "ESA says the saturation caused a large error in the estimated attitude, the direction the lander was pointing.", "The inquiry lists more weaknesses. Saturation was the start of the chain."], ["4.7.2", "4.2.6", "LO3"],
  "A robotic system lost through a problem from topic 3.", stage="Apply", format="H", data="E15; both strips schematic, no recorded values", evidence=["E15"])
new("wearable-missing-case", 7, "apply", "A wearable can keep working when one sensor goes silent.",
  ["One sensor was missing. Researchers estimated its input.", "In seven health tasks, accuracy stayed within 5% of the complete data.", "Paper: missing sensor data (4.2, 4.3). Step: filling."],
  ["Sensor absent", "Estimated input", "Schematic"], "Good accuracy of the whole system does not prove that each estimated value is right.",
  "Two sensor lanes at the left lead into a classifier tile. Its result window is at the right. The lower lane has a plug.",
  ["Run two blue cards into the classifier. Its result appears above the exit.", "Pull the plug of the lower lane. Its slot stays empty. Slide a dashed green estimate into it. [Text 1]", "Run the pair again. The second result lands beside the first with a bracket of 5%. [Text 2]", "Light the topic cards for gap and filling. Keep the green card dashed. [Text 3] [Remember]"],
  ["The estimate is an input for the model, not a recovered measurement.", "The authors chose the estimate with the classifier in mind.", "The study covers one missing sensor at a time."], ["4.7.3", "4.3.5", "4.2.1", "LO3"],
  "Documented use of filling before an AI model.", stage="Apply", format="S", data="E1; schematic lanes", evidence=["E1"])

def main_item(i, ref):
    S[i]["plan_refs"] = [ref] + [x for x in S[i]["plan_refs"] if x != ref]
main_item("repair", "4.4.5"); main_item("detrend", "4.5.5"); main_item("offset-result", "4.5.6"); main_item("constant-offset", "4.5.1")

def swap(i, field, old, word):
    n = [x.replace(old, word) for x in S[i][field]] if isinstance(S[i][field], list) else S[i][field].replace(old, word)
    assert n != S[i][field], (i, old); S[i][field] = n
swap("smoke-map", "talk", "Topics 2, 4 and 5 show", "Topics 2 and 6 show")
swap("ai-needs-checked-data", "talk", "In topic 5 we", "In topic 6 we")
swap("applications", "visual", "a room logger, robot arm, wristband and solar panel", "an air sensor, a lander, a wristband and a solar panel")

# ---- order, topics, terms
drop = {"squared-departures", "fill-centre-shift", "room-logger-case", "robot-encoder-case", "wearable-mask-case"}
after = {"quality": ["error-sources"], "repeat-trials": ["reliable-record"], "motor-trace": ["common-problems", "gate-register", "duplicate-reading", "invalid-reading", "irregular-interval"],
         "tare": ["baseline-level"], "unit-change": ["orbiter-units"], "new-peak": ["choose-scale"], "applications": ["air-sensor-case", "mars-lander-case", "wearable-missing-case"]}
old_ids = [s["id"] for s in b["slides"]]
order = [x for i in old_ids for x in [i, *after.get(i, [])] if x not in drop]
three = {"common-problems", "gate-register", "duplicate-reading", "invalid-reading", "irregular-interval", "ceiling-stamp", "saturation", "range-test", "fault-hunt"}
for i in order:
    if S[i]["topic"] >= 3 and i not in three: S[i]["topic"] += 1
b["slides"] = [S[i] for i in order]
T = b["topics"]
for t in T:
    if t["n"] >= 3: t["n"] += 1
T[1].update(take_home=["Compare with a reference and repeat.", "Use SNR to compare powers. Trust needs reasons."], covers=["4.1"])
T.insert(2, {"n": 3, "name": "Spot common problems", "take_home": ["Read the raw list first.", "Copies, codes, uneven times and capped peaks change every later result."], "covers": ["4.2"]})
r = S["route"]; r["text"] = [t["name"] for t in T]; r["visual"] = "Eight road-map cards on the blue panel. Draw columns, dartboard, gate register, open tile, parcel, scale, ruler, then a review tray."
r["animation"][0] = r["animation"][0].replace("seven", "eight")
S["baseline"]["visual"] = S["baseline"]["visual"].replace("fifth", "sixth"); S["scaling"]["visual"] = S["scaling"]["visual"].replace("sixth", "seventh")
add = [("signal reliability", ["reliable", "reliability"], "The reasons we have to trust a record: it is complete, it repeats and it agrees with a reference.", "Completeness = valid ÷ expected readings", "18 ÷ 20 = 90%", "reliable-record"),
 ("duplicate", ["duplicate", "duplicates"], "One measurement stored more than once.", "It counts twice in the mean", "2, 4, 9 has mean 5; 2, 4, 9, 9 has mean 6", "duplicate-reading"),
 ("invalid reading", ["invalid reading"], "A stored value that cannot be a real measurement, such as an error code.", "Valid only if minimum ≤ reading ≤ maximum of the sensor", "−999 on a sensor with range 0 to 50 mm/s", "invalid-reading"),
 ("irregular sampling", ["irregular sampling"], "The time steps between readings are not equal.", "Interval = this time − previous time", "0, 2, 4, 7, 8 ms gives 2, 2, 3, 1 ms", "irregular-interval"),
 ("baseline", ["baseline"], "The level a signal starts from when nothing happens.", "Corrected = reading − baseline", "7 − 2 = 5 mm/s", "baseline-level")]
have = {x["term"].lower() for x in b["terms"]}
for term, words, meaning, maths, example, slide in add:
    assert term not in have, term
    need.append({"term": term, "words": words}); b["terms"].append(dict(term=term, meaning=meaning, maths=maths, example=example, slide=slide))
for x in b["terms"]:
    assert x["slide"] in order, x

# ---- minutes back to 180, a quarter at a time from the longest slides
extra = sum(s["minutes"] for s in b["slides"]) - 180
print("to trim", extra)
while extra > 0:
    for s in sorted((s for s in b["slides"] if s["minutes"] >= 2), key=lambda s: -s["minutes"]):
        if extra <= 0: break
        s["minutes"] -= 0.25; extra -= 0.25
b["plan_changes"] = [c for c in b["plan_changes"] if c["item"] != "Lesson plan timings"]
m = lambda n: sum(s["minutes"] for s in b["slides"] if s["topic"] == n)
b["plan_changes"].append({"type": "correct", "item": "Lesson plan timings", "current": "15, 25, 35, 55, 35 and 15 minutes across the six activities.",
  "proposed": "Opening and close %g, then topics 1 to 8: %s minutes." % (m(0), ", ".join("%g" % m(n) for n in range(1, 9))), "reason": "Section 4.2 now has its own topic and every lesson-plan item has its own slide.", "evidence": []})
rev = {x["slide"]: x for x in b["review"]}
fresh = {i for i in order if i not in old_ids}
b["review"] = [dict(slide=i, verdict="not reviewed", philosophy="", feedback="", decision="New", reason="Closes a gap in the lesson-plan coverage or replaces a simulated case.") if i in fresh else rev[i] for i in order]
(W / "terms.json").write_text(json.dumps(need, ensure_ascii=False, indent=1), encoding="utf8")
(W / "evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf8")
(W / "draft.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf8")
print(len(order), "slides", [(n, m(n)) for n in range(9)])
