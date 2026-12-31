"""v7 -> v8: only documented cases in the opening, each with its missing step. Run once from the repository root; not after the lecturer has edited v8."""
import json
from pathlib import Path
W = Path("slides/part4_signal_preprocessing/storyboard")
b = json.loads((W / "_work/draft_v7.json").read_text(encoding="utf8"))
S = {s["id"]: s for s in b["slides"]}
E = {e["id"]: e for e in json.loads((W / "_work/evidence_v7.json").read_text(encoding="utf8"))}
del E["E12"]  # supported only the invented motor
E["E10"].update(claim="Lion Air flight 610, 29 October 2018: the replacement left angle-of-attack sensor had been mis-calibrated during an earlier repair and read about 21° higher than the right one. The error was not detected during the repair, and the investigation could not determine that the installation test was performed properly. MCAS relied on a single such sensor.",
  who="KNKT, Indonesian accident investigators", source="Final Report KNKT.18.10.35.04, contributing factors 3, 6 and 7", year=2019, type="investigation report",
  url="https://knkt.go.id/Repo/Files/Laporan/Penerbangan/2018/KNKT.18.10.33.04-Final-Report.pdf",
  quote="had been mis-calibrated during an earlier repair. This mis-calibration was not detected during the repair.",
  checked="yes", check_note="Official report opened and read: PDF page 217 (printed 215), test details printed 185-186. The file name says 33.04, the cover says 35.04. 189 people died: no crash scene. The report lists nine contributing factors; the sensor appears in factors 3, 5, 6 and 7.")
E["E14"] = dict(id="E14", claim="Qantas flight 72, 7 October 2008: one air data unit sent intermittent false values (spikes). Recorded angle of attack 1 went from 2.1° to 50.625° and back over three successive one-second samples. The flight computers averaged AOA 1 and AOA 2; spikes 1.2 s apart passed their check and they commanded a pitch-down. At least 110 passengers and 9 crew were injured.",
  role="for", who="Australian Transport Safety Bureau (ATSB)", source="Final Report AO-2008-070, In-flight upset, Airbus A330-303, VH-QPA", year=2011, type="investigation report",
  url="https://www.atsb.gov.au/sites/default/files/investigation-reports/ao2008070.pdf", quote="it could not manage a scenario where there were multiple spikes in AOA from one ADIRU that were 1.2 seconds apart",
  slide_idea="The real recorded spike and the average it produced.", checked="yes",
  check_note="Official report read in full-text copy (web.archive.org copy of atsb.gov.au/media/3532398/ao2008070.pdf). Abstract PDF page 9; recorded values page 60-61, printed 40-41; algorithm printed 73-75. The 26° is from the simulation study in the report: 'based on an average of an AOA 1 spike of 50.6° and an AOA 2 value of 2.3°'.")
E["E13"].update(url="https://polen.itu.edu.tr/entities/publication/c845dd53-e08f-42aa-b0f9-b86ca5775d4a/full",
  check_note="Abstract read at the university record of a co-author (link). Paper: doi.org/10.1016/j.snb.2012.01.074. Data: archive.ics.uci.edu/dataset/224. The full paper is behind a paywall, so no accuracy numbers are shown.")
E["E9"].update(claim="In October 1983 NASA's satellite processing flagged Antarctic ozone below 180 DU. South Pole data showed about 300 DU and cast doubt on the satellite; in 1986 the South Pole group reported these observations invalid, because wrong channels had been read. Farman and others published the ozone loss in Nature in May 1985.",
  check_note=E["E9"]["check_note"] + " Account by a NASA climate scientist with statements of the team, not an investigation report. Related papers: Farman 1985, nature.com/articles/315207a0; Stolarski 1986, nature.com/articles/322808a0. The name 'missing step' is ours.")
E["E11"]["check_note"] += " Cleaning rule read in section 3.2: 24 h values are flagged when channels A and B disagree. The name 'missing step' for the raw data is ours."

def why(**k):
    return {**dict(topic=0, kind="why", concept="", controls="", remember=""), **k}
S["why-preprocessing"].update(minutes=1, labels=["Illustration", "Sensor", "Record", "Analysis", "Decision"], data="illustration of the idea; the real cases follow", evidence=["E14", "E10"],
  visual=S["why-preprocessing"]["visual"].replace("a sensor on a motor", "a sensor"))
S["why-preprocessing"]["talk"][-1] = "This drawing is only the idea. Now five real cases, each with its source."
qantas = why(id="false-spikes", stage="Understand", format="H", minutes=1.75, headline="False sensor spikes made an airliner pitch down.",
  text=["Qantas flight 72, 2008: sensor 1 jumped from 2.1° to 50.6° and back.",
        "The computers averaged two sensors: (50.6 + 2.3) ÷ 2 ≈ 26°. They pushed the nose down. At least 119 people were injured.",
        "Missing step: rejecting repeated spikes."],
  labels=["Sensor 1", "Sensor 2", "Average", "Angle of attack (°)"],
  visual="Angle of attack from 0 to 60° against three successive samples, 1 s apart. Sensor 1 in amber: 2.1, 50.6, 2.1. Sensor 2 in blue, level at 2.3. A small side view of a wing shows the angle between wing and airflow.",
  animation=["Show the wing and tilt it slightly, so the angle to the airflow opens. Draw the two axes.",
             "Plot sensor 2 as a level blue line. Plot sensor 1 sample by sample: 2.1, then 50.6, then 2.1 again. [Text 1]",
             "At the spike, a grey marker moves to the middle between 50.6 and 2.3 and stops at 26. The small aircraft tilts nose down by a few degrees. [Text 2]",
             "A gate closes on the amber spike and the grey marker drops back to about 2. The aircraft levels. [Text 3]"],
  data="E14: recorded sensor 1 values 2.1, 50.625, 2.1 (report section 1.11.4). Average 26° from the report's simulation study with 50.6 and 2.3. The last step is a schematic of the remedy, not a recording",
  rationale="A real record in which one false reading changed a decision. The average of two sensors was pulled away by one outlier: students meet this again with the mean and the median in topic 1.",
  talk=["The angle of attack is the angle between the wing and the oncoming air.", "The computers did have a check: after a spike they held the last good value for 1.2 seconds. A second spike exactly 1.2 seconds later got through.",
        "The report says the check was very effective in general, and that the manufacturer redesigned it afterwards.", "At least 110 passengers and 9 crew members were injured. Many were not wearing a seat belt."],
  plan_refs=["4.2.4", "4.4.4", "LO3"], evidence=["E14"])
lion = why(id="unchecked-offset", stage="Understand", format="I", minutes=1.5, headline="An undetected 21° sensor error contributed to a crash.",
  text=["Lion Air flight 610, 2018: a replacement sensor read about 21° too high.",
        "It had been mis-calibrated during an earlier repair. One flight system relied on this single sensor.",
        "Missing step: a calibration check that finds the offset. The error was not detected."],
  labels=["Left sensor", "Right sensor", "Schematic"],
  visual="A sober bench diagram with one angle dial. Blue pointer for the right sensor, amber pointer for the left sensor. No aircraft and no crash scene.",
  animation=["Show the dial with the blue pointer of the right sensor.",
             "Swing the amber pointer in. It stops 21° above the blue one. Draw the arc between them. [Text 1]",
             "Turn both sensors slowly together. The amber pointer always stays 21° higher. A line leads only from the amber sensor to the flight system. [Text 2]",
             "Bring in a fixed reference mark. The amber pointer misses it by 21° and a check tag stays empty beside it. [Text 3]"],
  data="E10: about 21° between left and right sensor; the dial and the pointer positions are schematic",
  rationale="A steady error hides, because every reading looks smooth and plausible. Only a comparison with a reference shows it. This prepares systematic error and offset.",
  talk=["189 people died, so we speak about this with respect.", "The report lists nine contributing factors. The sensor was not the only cause.",
        "The investigators could not determine that the installation test was performed properly. The test values had not been recorded.", "A spike is visible. A constant error is not."],
  plan_refs=["4.1.4", "4.5.6", "LO3"], evidence=["E10"])
S["smoke-map"].update(minutes=1.25, labels=["Raw", "Corrected", "Reference station", "Schematic"],
  text=["Raw low-cost PurpleAir sensors read fine dust (PM2.5) about 40% too high in most of the US.",
        "Missing step in the raw data: calibration. The correction cut the typical error from 8 to 3 µg/m³.",
        "The US smoke map uses it and removes doubtful readings."])
S["smoke-map"]["animation"][3] = "Recolour the map dots with the corrected values. One dot whose two channels disagree is taken off the map. Keep the amber raw bar visible beside the green one. [Text 3]"
S["smoke-map"]["talk"][-1] = "Each sensor has two channels. When they disagree, the reading is removed. Topics 2, 4 and 5 show the ideas behind this."
S["ai-needs-checked-data"].update(minutes=1.25, headline="Does AI make sensor checks unnecessary?", labels=["Gas A", "Gas B", "Trained boundary", "Schematic"],
  text=["Sixteen gas sensors recorded six gases over three years.", "The sensors drifted, and the trained classifiers got worse.",
        "Missing step: drift compensation. The authors then combined classifiers trained at different times, which coped well."])
S["ai-needs-checked-data"]["animation"][2] = "Draw two more boundaries, trained at later months, in dashed lines. A weighted vote of all three gives the moved dots their right name tags again. [Text 3]"
S["ai-needs-checked-data"]["talk"][1:3] = ["A classifier is a model that sorts readings into groups, here into gases. It learned what the sensors said in the first months.",
  "The authors repaired this inside the AI. In topic 5 we correct the drift in the readings themselves. Either way, somebody has to deal with it."]
S["ozone-flag"].update(minutes=1.25,
  text=["October 1983: NASA's processing flagged Antarctic ozone below 180 Dobson units (DU) as doubtful.",
        "The South Pole station showed about 300 DU. Its data were later reported invalid.",
        "Missing step: checking the reference too. The low values were real: the ozone hole."],
  labels=["180 DU cutoff", "Satellite", "South Pole", "About 300 DU", "Schematic"])
S["ozone-flag"]["visual"] = "Vertical ozone ruler in DU at left with an amber 180 cutoff. Blue satellite marks and a grey South Pole marker share the ruler. A report dated 1985 sits face down at right."
S["ozone-flag"]["animation"][2:] = ["Lower the grey South Pole marker to about 300 DU. Span the disagreement with a bracket. Then stamp the grey marker 'invalid'. [Text 2]",
  "Turn over the 1985 paper on the right. The amber flags on the blue marks turn into confirmed marks. Nothing was moved. [Text 3]"]
S["ozone-flag"]["talk"] = ["The flag was a mark of doubt. The team noticed the low values and looked into them.", "Their only quick comparison was the South Pole station, and that instrument had been read on the wrong channels.",
  "Farman and colleagues published the ozone loss in May 1985.", "On the Qantas flight the strange values were false. Here they were true. Telling them apart is what we learn today."]
S["repair"]["talk"] = [t for t in S["repair"]["talk"] if "stopped the motor in the opening" not in t]
for i, tag in (("preprocessing-cleanup", "Illustration"), ("preprocessing-organisation", "Illustration"), ("decibel-ladder", "Example"), ("straight-fill", "Example"), ("solar-loss", "Schematic"), ("monitor-design", "Illustration")):
    S[i]["labels"].append(tag)
out = []
for s in b["slides"]:
    out += [qantas, lion] if s["id"] == "motor-decision" else [s]
b["slides"] = out
rev = {r["slide"]: r for r in b["review"]}
new = {"false-spikes": "Replaces the invented motor. Every number is from the ATSB final report.", "unchecked-offset": "Back in the lecture, now from the official KNKT report and with the missing step.",
       "smoke-map": "Missing step added, checked in the paper.", "ai-needs-checked-data": "Missing step added. The remedy shown is now the one of the paper, not one I assumed.", "ozone-flag": "Missing step added: the reference itself was wrong."}
b["review"] = [dict(slide=s["id"], verdict="not reviewed", philosophy="", feedback="", decision="New" if s["id"] in ("false-spikes", "unchecked-offset") else "Adapted", reason=new[s["id"]]) if s["id"] in new else rev[s["id"]] for s in b["slides"]]
(W / "evidence.json").write_text(json.dumps(list(E.values()), ensure_ascii=False, indent=1), encoding="utf8")
(W / "draft.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf8")
print("minutes", sum(s["minutes"] for s in b["slides"]), [(s["id"], len(" ".join([s["headline"], *s["text"], *s["labels"]]).split())) for s in b["slides"][2:8]])
