"""v6 -> v7: a 'Why should I learn signal preprocessing?' section. Run once from the repository root; not after the lecturer has edited v7."""
import json
from pathlib import Path
W = Path("slides/part4_signal_preprocessing/storyboard")
b = json.loads((W / "_work/draft_v6.json").read_text(encoding="utf8"))
S = {s["id"]: s for s in b["slides"]}
ev = [e for e in json.loads((W / "evidence.json").read_text(encoding="utf8")) if e["id"] not in ("E11", "E12", "E13")]
ev += [
 dict(id="E11", claim="Raw PurpleAir low-cost sensors overestimate PM2.5 by about 40 % in most parts of the US. The final correction reduces the root mean square error from 8 to 3 µg/m³ (average reference concentration 9 µg/m³). Correction and data cleaning criteria are applied on the AirNow Fire and Smoke Map.",
  role="for", who="Barkjohn, Gantt and Clements, US EPA", source="Development and application of a United States-wide correction for PM2.5 data collected with the PurpleAir sensor", year=2021, type="paper",
  url="https://amt.copernicus.org/articles/14/4617/2021/", quote="The final PurpleAir correction reduces the root mean square error (RMSE) of the raw data from 8 to 3 µg m−3",
  slide_idea="Raw sensors read too high, the corrected values go onto the public map.", checked="yes", check_note="Read in the abstract. The 40 % holds for typical ambient and smoke-impacted conditions."),
 dict(id="E12", claim="Broken wires, loose connections or a loosely mounted accelerometer can produce faulty vibration readings; measurements taken during sensor overload are generally not valid and say little about the machine.",
  role="for", who="Fluke Reliability", source="Diagnosing Ski Slopes and Accelerometer Overload in Vibration Data", year="n.d.", type="manufacturer documentation",
  url="https://www.fluke.com/en-us/learn/blog/vibration/ski-slopes-accelerometer-overload-vibration-data", quote="An accelerometer overload reading may also result from intermittent electrical faults such as broken wires or loose connections.",
  slide_idea="A loose wire makes a spike that looks like a machine fault.", checked="yes", check_note="Supports the cause of the false reading only. The motor, its limit and the stop decision on the slide are a simulation. No year on the page."),
 dict(id="E13", claim="Sixteen chemical sensors recorded six gases over three years; the sensors drifted and this degraded the performance of the classifiers.",
  role="for", who="Vergara et al.", source="Chemical gas sensor drift compensation using classifier ensembles, Sensors and Actuators B 166-167", year=2012, type="paper",
  url="https://ui.adsabs.harvard.edu/abs/2012SeAcB.166..320V", quote="Experiments clearly indicate the presence of drift in the sensors during the period of three years and that it degrades the performance of the classifiers.",
  slide_idea="A trained model stays fixed while the sensor readings slide away from it.", checked="yes", check_note="Abstract read through a search result, data description on archive.ics.uci.edu/dataset/224. The authors' ensemble method copes well with drift: say so. Per-batch accuracies were not checked, so none are shown."),
]
def why(**k):
    return {**dict(topic=0, kind="why", concept="", controls="", remember=""), **k}
new = [
 why(id="why-preprocessing", stage="Understand", format="S", minutes=1.5, headline="Why should I learn signal preprocessing?",
  text=["Every later step trusts the readings it gets: an average, an alarm, an AI model.",
        "By itself, it cannot tell a sensor fault from a real event.",
        "Preprocessing checks and prepares the record first, so the decision rests on the signal."],
  labels=["Sensor", "Record", "Analysis", "Decision"],
  visual="Four stations on one line: a sensor on a motor, a strip of blue dots (the record), a grey analysis box, a decision lamp. An empty slot between record and analysis is outlined.",
  animation=["Blue dots travel from the sensor through the record and the analysis box. The lamp glows green.",
             "One amber dot leaves the sensor among the blue ones. The analysis box takes it in like all the others. [Text 1]",
             "The lamp turns red. Trace the red light back through the box to the single amber dot at the sensor. [Text 2]",
             "A checking tray slides into the empty slot. It lifts the amber dot out for inspection, the blue dots pass, and the lamp returns to green. [Text 3]"],
  data="illustration; E12 for faulty readings from wires and mounting",
  rationale="States the question of the whole lecture and answers it in one picture: a bad reading travels unnoticed to the decision unless somebody checks the record first.",
  talk=["Ask the question and wait: why not just use the readings as they are?", "The analysis box does exactly what it is told. It does not know where a number came from.",
        "Checking is not the same as deleting. The tray holds the reading for inspection.", "Next we see this with a motor."],
  plan_refs=["4.1.1", "LO3"], evidence=["E12"]),
 why(id="motor-decision", stage="Understand", format="H", minutes=2, headline="One loose wire could stop a healthy motor.",
  text=["Alarm rule: stop the motor above 2 m/s².", "The raw record peaks at 3.00 m/s². Decision: stop.",
        "We find one false reading at 24 ms and repair it. The peak is now 1.04 m/s². Decision: keep running."],
  labels=["Simulation", "Raw record", "Checked copy", "Alarm limit"],
  visual="Two stacked plots of the motor record A, 0–200 ms, −1.5 to 3.5 m/s², same axes, black alarm line at 2 m/s². Index 12 (24 ms) is set to 3.00 in the upper plot. A decision lamp stands at the right of each plot.",
  animation=["Draw the alarm line across both empty plots, with both lamps off. [Text 1]",
             "Draw the raw record from left to right. At 24 ms the dot jumps to 3.00, crosses the line and switches the upper lamp to red STOP. [Text 2]",
             "Zoom to the sensor cable: a loose contact opens for one instant at 24 ms. Mark the dot amber in the upper plot and leave it there.",
             "Copy the record to the lower plot. Lower only the 24 ms dot to its repaired value −0.27. The highest dot is now 1.04, below the line, and the lower lamp turns green. [Text 3]"],
  data="synthetic: A with index 12 set to 3; repaired with the local median −0.270; maximum of the copy 1.040 at 130 ms. Limit 2 m/s² is invented for teaching",
  rationale="The same motor gets two opposite decisions, and only the preprocessing differs. This is the plain answer to 'why should we apply it?'. The record returns in topic 4, where students learn how the repair is justified.",
  talk=["The motor never changed. Only one reading was wrong.", "Stopping a production line for a loose wire costs money. Ignoring a real impact costs more, so we must check.",
        "We knew the cause here because of a cable check. In topic 4 you learn how to find and justify such a repair.", "Now a real case, outside the factory."],
  plan_refs=["4.2.4", "4.4.4", "LO3"], evidence=["E12"]),
 why(id="smoke-map", stage="Apply", format="G", minutes=1.5, headline="A public smoke map corrects its sensors before showing them.",
  text=["Raw low-cost PurpleAir sensors read fine dust (PM2.5) about 40% too high in most of the US.",
        "Cleaning and correction cut the typical error from 8 to 3 µg/m³.", "People use this map to protect their health."],
  labels=["Raw", "Corrected", "Reference station"],
  visual="A schematic map with six sensor dots and one reference station. Beside it a vertical PM2.5 ruler with a black reference tick, an amber raw bar 40 % higher and an empty slot for the corrected bar.",
  animation=["Show the map with grey sensor dots and the black reference tick on the ruler.",
             "Raise the amber raw bar until it stands 40 % above the reference tick. Colour the map dots with this too-high value. [Text 1]",
             "Pass the amber bar through a correction gate. A green bar comes out close to the tick, while the error bracket shrinks from 8 to 3. [Text 2]",
             "Recolour the map dots with the corrected values, one after another. Keep the amber raw bar visible beside the green one. [Text 3]"],
  data="E11; schematic map and bars, no real locations",
  rationale="A real service where preprocessing stands between the sensor and a health decision, with a measured gain.",
  talk=["PM2.5 is dust small enough to go deep into the lungs.", "Typical error means the root mean square error against reference monitors. The average level was 9 µg/m³, so an error of 8 is nearly as large as the value.",
        "The sensors are useful because they are many and cheap, once they are corrected.", "This error was systematic. Topics 2 and 5 show how we find and remove it."],
  plan_refs=["4.1.4", "4.5.6"], evidence=["E11"]),
 why(id="ai-needs-checked-data", stage="Evaluate", format="V", minutes=1.5, headline="Does AI make preprocessing unnecessary?",
  text=["Researchers recorded six gases with 16 chemical sensors over three years.", "The sensors slowly drifted, so the trained models recognised the gases less well.",
        "AI also depends on the quality of its readings."],
  labels=["Gas A", "Gas B", "Fixed AI boundary", "Month"],
  visual="A plane with two clouds of dots, blue for gas A and green for gas B, and one fixed black boundary between them. A month counter from 0 to 36 stands above.",
  animation=["At month 0 train the model: draw the black boundary between the two clouds. Every dot gets the right name tag. [Text 1]",
             "Run the counter to 36. Both clouds slide slowly in the same direction while the boundary stays fixed. Dots that cross it get a wrong, amber name tag. [Text 2]",
             "Slide the drift back out of the readings. The clouds return to their sides and the tags become right again. [Text 3]"],
  data="E13; schematic clouds with two of the six gases, not the study data",
  rationale="Takes the strongest objection of today's students seriously. The model did not change; its input did.",
  talk=["You will hear: just give the raw data to the AI.", "The model learned what the sensors said in the first months. Later the same gas gave different readings.",
        "Some AI methods cope better with drift. The authors proposed one. They too had to deal with the drift.", "So should we simply remove everything that looks strange?"],
  plan_refs=["4.2.5", "4.7.3", "LO3"], evidence=["E13"]),
]
oz = S["ozone-flag"]
oz.update(headline="Then why not simply delete every strange reading?", minutes=1.5,
          rationale="The counterweight to the motor: there the strange reading was false, here it was the discovery. Students see that preprocessing is a decision, not a deletion.")
oz["talk"] = oz["talk"][:3] + ["The motor spike was false and the ozone values were true. Telling them apart is what we learn today.", "These are the steps we use."]
S["repair"]["talk"].insert(0, "This is the spike that stopped the motor in the opening. Now we can justify the repair.")
S["recap-route"]["talk"].insert(0, "Back to the first question: why preprocess? Because the decision is only as good as the record.")
drop = {"angle-offset", "wearable-loss", "ai-objection", "ozone-flag"}
at = [s["id"] for s in b["slides"]].index("angle-offset")
rest = [s for s in b["slides"] if s["id"] not in drop]
b["slides"] = rest[:at] + new + [oz] + rest[at:]
note = {s["id"]: "New opening, asked for by the lecturer: it answers 'Why should I learn signal preprocessing?'" for s in new}
note["ozone-flag"] = "Kept as the counterexample, with a new headline and place."
old = {r["slide"]: r for r in b["review"]}
b["review"] = [{**old.get(s["id"], {}), "slide": s["id"], "verdict": "not reviewed", "philosophy": "", "feedback": "", "decision": "New" if s["id"] != "ozone-flag" else "Adapted", "reason": note[s["id"]]}
               if s["id"] in note else old[s["id"]] for s in b["slides"]]
(W / "evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf8")
(W / "draft.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf8")
