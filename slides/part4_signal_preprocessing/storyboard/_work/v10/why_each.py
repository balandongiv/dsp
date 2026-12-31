"""v9 -> v10: one documented reason to learn every lesson-plan item, and six more analogies.
Run once from the repository root; not after the lecturer has edited v10."""
import json
from pathlib import Path
W = Path("slides/part4_signal_preprocessing/storyboard"); K = W / "_work"
b = json.loads((K / "draft_v9.json").read_text(encoding="utf8"))
ev = json.loads((K / "evidence_v9.json").read_text(encoding="utf8"))
L = b["slides"]
at = lambda i: next(n for n, s in enumerate(L) if s["id"] == i)
def E(id, who, source, year, type, url, quote, claim, note):
    ev.append(dict(id=id, claim=claim, role="for", who=who, source=source, year=year, type=type, url=url, quote=quote, slide_idea="", checked="yes", check_note=note + " The link to the subtopic is ours."))
def why(before, ref, id, head, text, labels, visual, anim, talk, evid, rationale, fmt="H", extra=()):
    assert len(anim) == 3 and len(text) == 3, id
    L.insert(at(before), dict(topic=L[at(before)]["topic"], kind="why", concept="", controls="", remember="", id=id, stage="Understand", format=fmt, minutes=1.25,
        headline=head, text=text, labels=labels + ["Schematic"], visual=visual, animation=[f"{a} [Text {n}]" for n, a in enumerate(anim, 1)],
        data=f"{evid}: numbers in the text; the drawing is schematic", rationale=rationale, talk=talk, plan_refs=[ref, *extra], evidence=[evid]))
def picture(before, ref, id, head, concept, labels, remember, visual, anim, talk, rationale, fmt="M"):
    anim = anim[:-1] + [anim[-1] + " [Remember]"]
    L.insert(at(before), dict(topic=L[at(before)]["topic"], kind="analogy", concept=concept, controls="", remember=remember, id=id, stage="Understand", format=fmt, minutes=1,
        headline=head, text=[], labels=labels, visual=visual, animation=anim, data="illustration", rationale=rationale, talk=talk, plan_refs=[ref], evidence=[]))

# ================= 4.1
E("E17", "CERN", "OPERA experiment reports anomaly in flight time of neutrinos (updates of 2012)", 2012, "official page", "https://home.cern/news/press-release/cern/opera-experiment-reports-anomaly-flight-time-neutrinos-cern-gran-sasso",
  "the original OPERA measurement can be attributed to a faulty element of the experiment’s fibre optic timing system", "In 2011 neutrinos seemed to travel faster than light. In 2012 CERN attributed the result to a faulty part of the fibre optic timing system.", "Page read in the web archive copy of 2020; the live page did not open from here.")
why("error-sources", "4.1.1", "why-error-sources", "Why learn the sources of error? One cable part made particles look too fast.",
  ["CERN experiment, 2011: neutrinos seemed faster than light.", "2012: a faulty part of the fibre optic timing system explained it.", "Learn it to know where to search."], ["Detector", "Fibre", "Clock"],
  "A signal path from a clock through a fibre to a detector. A stopwatch above it, with a light marker and a neutrino marker.",
  ["Race the neutrino marker against the light marker. The neutrino crosses the finish line first and a question mark appears.", "Walk a lamp along the signal path. It stops at the fibre and shows a loose part. The stopwatch corrects itself.", "Draw the neutrino marker again. It now arrives with the light, and the whole path stays lit."],
  ["Nobody had made a calculation mistake. The error sat in the measuring chain.", "CERN reported two possible effects at first and then tested them."], "E17", "Shows that a wrong world-class result came from one part of the chain, so the list of error sources is a search map.")
E("E18", "NASA", "Hubble's Mirror Flaw; Hubble optics page", "undated", "official page", "https://science.nasa.gov/mission/hubble/observatory/design/optics/hubbles-mirror-flaw/",
  "Hubble’s main mirror had the wrong shape because of a lens spacing error", "Hubble's main mirror was extremely smooth but had the wrong shape. A lens in the test device was misplaced by 1.3 mm.", "Second NASA page read for the smoothness and the 1/50 of a hair: https://science.nasa.gov/mission/hubble/observatory/design/optics/ .")
why("target", "4.1.2", "why-accuracy-precision", "Why learn accuracy and precision? Hubble’s smooth mirror had the wrong shape.",
  ["Hubble’s mirror was ground to the right smoothness, not the right curve.", "The test device was wrong: one lens sat 1.3 mm off. Images were blurry.", "Learn it because careful work can still be wrong."], ["Planned curve", "Real curve"],
  "A mirror in cross-section with a planned black curve and a blue real curve, the difference strongly enlarged. A star image at the right.",
  ["Slide a fingertip along the blue surface. It finds no bump at all.", "Lay the black planned curve over it. The edge of the blue curve is too flat, and the star at the right turns into a blur.", "Put a second, independent ruler beside the test device. It shows the gap that the first one could not see."],
  ["The error at the edge was about 1/50 of the width of a human hair.", "The device was consistent. It was consistently wrong."], "E18", "Separates the two words with a case in which one was excellent and the other failed.", "G")
E("E19", "BEA, French accident investigation bureau", "Final report on flight AF 447, presentation of 5 July 2012", 2012, "investigation report", "https://bea.aero/fileadmin/uploads/tx_elyextendttnews/presentation.rapport.final.05juillet2012.en_04.pdf",
  "The temporary inconsistency between the measured speeds, following the obstruction of the Pitot probes by ice crystals", "Air France flight 447, 2009: ice crystals blocked the speed probes, the measured speeds disagreed and the autopilot disconnected. It was the first event in the sequence leading to the accident.", "The BEA presentation of the final report was read, not the full report. The report lists several further causes, including crew actions.")
why("reliable-record", "4.1.3", "why-reliability", "Why learn signal reliability? Three speed sensors stopped agreeing.",
  ["Air France 447, 2009: ice blocked the speed probes.", "The measured speeds disagreed and the autopilot disconnected. This began the sequence to the crash.", "Learn it to decide when a signal can be trusted."], ["Speed 1", "Speed 2", "Speed 3"],
  "Three speed dials in a row, needles together. Ice crystals drift towards the probes above them.",
  ["Let ice crystals settle on the probes. The needles start to move although the aircraft does not change its speed.", "The three needles now point in different directions. The autopilot lamp goes out.", "Place a tick or a question mark on each dial by comparing it with the other two."],
  ["The report names more causes, including the reaction of the crew.", "Agreement between sensors is one of the checks we define next."], "E19", "Reliability is about trust between sources; here the disagreement itself was the warning.", "G")
E("E20", "Sjoding and colleagues, New England Journal of Medicine", "Racial Bias in Pulse Oximetry Measurement", 2020, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7808260/",
  "found in 88 of 749 arterial blood gas measurements in Black patients (11.7%", "With a normal-looking oximeter reading of 92 to 96%, low blood oxygen (below 88%) was found in 11.7% of measurements in Black patients and 3.6% in White patients.", "Full text of the letter read on PMC, first cohort. The paper speaks of bias; the word systematic error is ours.")
why("random-error", "4.1.4", "why-error-types", "Why learn two types of error? One finger sensor misses more in one group.",
  ["The oximeter showed 92 to 96%. The blood test showed below 88%.", "This happened in 11.7% of tests in Black patients, 3.6% in White patients.", "Learn it because repeating cannot remove a systematic error."], ["Oximeter", "Blood test"],
  "A finger clip and a blood tube over one oxygen scale from 80 to 100%. Two rows of 100 dots below.",
  ["The finger clip shows a value in the safe zone. The blood tube marks a point below 88 on the same scale.", "Colour about 12 dots of 100 in the upper row and about 4 in the lower row.", "Repeat the finger reading five times. The five points fall close together and all stay too high."],
  ["A random error would hit both groups alike.", "This part of the study used 10,789 pairs of readings from one hospital group."], "E20", "A miss that depends on a condition is the essence of systematic error, and it affects people.", "I")
E("E21", "LIGO and Virgo collaborations", "Observation of Gravitational Waves from a Binary Black Hole Merger", 2016, "paper", "https://arxiv.org/abs/1602.03837",
  "observed with a matched-filter signal-to-noise ratio of 24", "The first gravitational wave was observed with a signal-to-noise ratio of 24 and a false alarm rate below 1 in 203 000 years.", "Abstract read. The matched-filter SNR is defined differently from the simple power ratio on our slides.")
why("cafe-voice", "4.1.5", "why-snr", "Why learn SNR? It supported the first detection of a gravitational wave.",
  ["LIGO, 2015: two black holes merged and the detectors moved.", "SNR 24, false alarm rate below 1 in 203,000 years.", "Learn it to say how far a signal stands above noise."], ["Noise", "Signal"],
  "A flat, noisy trace with a short wave of rising speed hidden inside. An SNR gauge beside it.",
  ["Draw only the noisy trace. Then two dark discs spiral into each other above it and a short wave enters the trace.", "Raise the gauge to 24. A small counter for false alarms stays at zero.", "Shrink the wave until it disappears in the noise, and let the gauge fall with it."],
  ["LIGO uses a more advanced SNR than the one we calculate today. The idea is the same.", "Without a number for the noise, nobody could have called it a discovery."], "E21", "Gives SNR a purpose before its formula: it decides whether a claim can be made.", "S")
E("E22", "Matejka and Fitzmaurice, Autodesk Research", "Same Stats, Different Graphs", 2017, "paper", "https://www.research.autodesk.com/publications/same-stats-different-graphs/",
  "each dataset has the same summary statistics (mean, standard deviation, and Pearson’s correlation) to two decimal places", "Very different point pictures, one of them a dinosaur, share the same mean, SD and correlation to two decimals.", "Page of the authors' institution read. The data are constructed for teaching, not measured.")
why("fault-hunt", "4.1.6", "why-visual-inspection", "Why look at raw signals? A dinosaur can hide behind normal statistics.",
  ["Researchers built different pictures with the same mean and SD.", "x mean 54.26 and x SD 16.76 fit all of them, even a dinosaur.", "Learn it because a table can hide the shape."], ["Mean", "SD"],
  "A small table with mean and SD on the left. An empty plot on the right.",
  ["Show the table alone. Its two numbers look ordinary.", "Points fall into the plot and form a dinosaur. They then move into a star and into lines while the table stays unchanged.", "Cover the table and keep the plot. The three shapes stand side by side."],
  ["The data are constructed to prove the point.", "Always plot before you calculate."], "E22", "The strongest argument for looking: the summary of topic 1 cannot see what the eye sees.", "V")
E("E23", "Anaconda", "2020 State of Data Science", 2020, "survey", "https://know.anaconda.com/rs/387-XNW-688/images/Anaconda-SODS-Report-2020-Final.pdf",
  "tasks of data loading and cleansing", "Data professionals reported 19% of their time for loading and 26% for cleansing data.", "Report read; 1099 people answered this question. A company survey, self-reported.")
why("preprocessing-cleanup", "4.1.7", "why-five-steps", "Why learn the preprocessing steps? They take a large share of real data work.",
  ["Survey 2020: 26% of working time goes to cleaning data, 19% to loading it.", "Training models takes 12%.", "Learn the steps to do this work in a planned order."], ["Loading", "Cleaning", "Training", "Other"],
  "A clock face used as a ring chart, empty at first. Around it five blank step cards.",
  ["Fill 19 parts of 100 for loading and 26 parts for cleaning. The ring is almost half full.", "Add a slim slice of 12 parts for training a model. The other tasks fill the rest in grey.", "Turn over the five step cards one after another and place them along the cleaning slice."],
  ["1099 people answered this question. They estimated their own time.", "The next picture shows the same work in a kitchen."], "E23", "Tells students the steps are the daily work of the job, not a formality.", "I")
picture("preprocessing-cleanup", "4.1.7", "kitchen-prep", "A cook prepares the vegetables before cooking.", "preparation", ["Wash", "Remove", "Cut", "Cook"], "Preparation comes before the main work. It removes what does not belong and keeps what does.",
  "A kitchen board from the side with a muddy carrot, a bad leaf and good vegetables. An empty pot at the right.",
  ["Rinse the carrot under the tap until the mud is gone.", "Lift the bad leaf away. Leave an unusual but healthy tomato on the board.", "Cut the vegetables into equal pieces and slide them into the pot."],
  ["Washing is like cleaning a record. Equal pieces are like a common scale.", "The strange tomato stays: unusual is not the same as bad."], "The overview of the steps had no everyday picture.")
E("E24", "Shaffer and Ginsberg, Frontiers in Public Health", "An Overview of Heart Rate Variability Metrics and Norms", 2017, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC5624990/",
  "The SDNN is the \"gold standard\" for medical stratification of cardiac risk when recorded over a 24 h period", "SDNN, the SD of the times between normal heartbeats over 24 h, is used to grade cardiac risk: below 50 ms unhealthy, 50 to 100 ms compromised, above 100 ms healthy.", "Full text section on SDNN read.")
why("column-workshop", "4.1.8", "why-descriptive-statistics", "Why learn descriptive statistics? One SD helps to grade heart risk.",
  ["Doctors record the time between normal heartbeats for 24 hours.", "SD below 50 ms: unhealthy. Above 100 ms: healthy.", "Learn it because one number can summarise a whole day."], ["Beat interval", "SD"],
  "A row of heartbeats with uneven spacing. Below it a ruler for SD from 0 to 150 ms with two marks at 50 and 100.",
  ["Let the heart beat along the row. A small bar between two beats shows each interval, and the bars differ a little.", "Collect the bars into one pointer on the ruler. Show a narrow set below 50 and a wide set above 100.", "Fold the long row of a whole day into the single pointer."],
  ["Here more variation is a good sign, which surprises many people.", "The numbers are for 24-hour recordings only. It is not a self-test."], "E24", "The first statistics slide needs a decision that depends on the number.", "S")

# ================= 4.2
E("E25", "Public Health England", "PHE statement on delayed reporting of COVID-19 cases", 2020, "official page", "https://www.gov.uk/government/news/phe-statement-on-delayed-reporting-of-covid-19-cases",
  "15,841 cases between 25 September and 2 October were not included in the reported daily COVID-19 cases", "15,841 positive COVID-19 cases were missing from the reported daily figures of England in autumn 2020 because of a technical issue in an automated process.", "Statement read. The spreadsheet limit reported by the press is not in this statement, so it is not used.")
why("bridge", "4.2.1", "why-missing-data", "Why learn about missing data? 15,841 COVID cases were left out of the count.",
  ["England, 2020: an automated transfer of test results failed.", "15,841 positive cases were missing from the daily figures.", "Learn it because a lost value rarely announces itself."], ["Reported", "Missing"],
  "Eight daily bars in blue. A conveyor belt carries result cards towards them.",
  ["Cards ride the belt towards the bars. A flap opens and some cards drop out of sight while the belt keeps running.", "Raise hollow bars above the blue ones to show the lost cards.", "Compare the number of cards sent with the number received. A red mark appears on each unequal day."],
  ["The patients themselves got their results. The totals and the contact tracing were affected.", "A simple count at both ends reveals such a loss."], "E25", "A large, official case in which missing entries changed a public number.", "I")
E("E26", "Barz and Denzler, Journal of Imaging", "Do We Train on Test Data? Purging CIFAR of Near-Duplicates", 2020, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8321059/",
  "3.3% and 10% of the images from the test sets of these datasets have duplicates in the training set", "In two famous image collections, 3.3% and 10% of the test images also exist, nearly identical, in the training set.", "Abstract and results read. Images, not sensor signals: an analogy for repeated rows.")
why("gate-register", "4.2.2", "why-duplicates", "Why learn about duplicates? Copies can turn an AI exam into a memory test.",
  ["Two famous image sets train and test AI.", "3.3% and 10% of the test images had near copies in the training set.", "Learn it because a copy counts twice and can flatter a result."], ["Training", "Test", "Copy"],
  "Two trays of picture cards: a large one for training, a small one for the exam.",
  ["Deal cards into the training tray and the exam tray.", "Turn over ten exam cards. One lights up together with its twin in the training tray.", "Remove the twin from the exam. The score bar drops a little and is marked fair."],
  ["The authors warn that copies may bias the comparison of methods.", "The same happens with sensor rows that are stored twice."], "E26", "Shows a consequence of duplicates that matters to students who will train models.", "V")
E("E27", "R package mlbench", "Pima Indians Diabetes Database, documentation", "undated", "documentation", "https://search.r-project.org/CRAN/refmans/mlbench/html/PimaIndiansDiabetes.html",
  "closer inspection of the data shows several physical impossibilities, e.g., blood pressure or body mass index of 0", "A widely used diabetes data set contains blood pressure and body mass index values of 0. The corrected version marks them as missing.", "Documentation page read. The page does not say why the zeros were stored.")
why("invalid-reading", "4.2.3", "why-invalid", "Why learn about invalid readings? A data set lists people with zero blood pressure.",
  ["A well-known diabetes data set was said to have no missing values.", "It holds blood pressure and body mass index values of 0. Both are impossible.", "Learn it because a computer accepts any number."], ["Blood pressure", "Possible range"],
  "A table with a few blood pressure rows, one of them 0. A ruler with a green band for possible values.",
  ["Scroll through the rows. A green stamp confirms that nothing is missing.", "Stop at the row with 0. The pointer on the ruler lands far outside the green band.", "Replace the 0 with an empty, marked slot. The average bar above the table rises."],
  ["The corrected version of the data set marks these zeros as missing.", "A zero is dangerous because it looks like a normal number."], "E27", "An impossible value inside a well-known data set, visible to everyone who looks.", "I")
E("E28", "NOAA Pacific Marine Environmental Laboratory", "DART tsunami detection algorithm", "undated", "official page", "https://nctr.pmel.noaa.gov/tda_documentation.html",
  "screen the pressure values for instrumental spikes that might falsely trip the algorithm", "Deep-ocean tsunami gauges report when the pressure differs from the prediction by more than 30 mm in the North Pacific. They screen out instrument spikes with a second threshold of 100 mm.", "Page read. Units are mm of water height.")
why("parcel", "4.2.4", "why-spikes", "Why learn about spikes? A tsunami gauge must not wake up for a glitch.",
  ["Ocean gauges report when the water differs by 30 mm from the forecast.", "They first screen out instrument spikes, with a limit of 100 mm.", "Learn it because one false sample can start an alarm."], ["Forecast", "Measured", "30 mm"],
  "A pressure gauge on the sea floor. Above it a flat trace with a band of 30 mm around the forecast.",
  ["Let the trace follow the slow tide inside the band. The gauge sleeps.", "One sample jumps far out of the band. The gauge lifts one eye, checks the next sample and goes back to sleep.", "Now a real wave leaves the band and stays outside. The gauge sends its report."],
  ["The rule was written for a system that has to run alone for months.", "Wave and spike both cross the line. Their length tells them apart."], "E28", "An alarm system whose designers had to handle spikes on purpose.", "S")
E("E29", "Barnoud and colleagues, Geophysical Research Letters", "Contributions of Altimetry and Argo to Non-Closure of the Global Mean Sea Level Budget Since 2016", 2021, "paper", "https://archimer.ifremer.fr/doc/00702/81362",
  "errors in Argo salinity measurements are responsible for about 40 % of the budget error", "After 2016 the sum of the known causes no longer matched the measured sea level rise. Errors of drifting salinity sensors explain about 40% of the misfit.", "Abstract and plain-language summary read. Sensor drift as the cause of the salinity error: Wong et al. 2023, https://essd.copernicus.org/articles/15/383/2023/ , also read.")
why("swing-reference", "4.2.5", "why-drift", "Why learn about sensor drift? Ocean robots slowly began to report saltier water.",
  ["After 2015 many salinity sensors on ocean floats drifted.", "Their errors explain about 40% of the misfit in the sea level budget after 2016.", "Learn it because drift looks like a real trend."], ["True", "Drifting sensor", "Year"],
  "A float in the ocean beside a salinity plot over several years.",
  ["Let two sensors start together on one level. One of them climbs very slowly.", "Below, a balance compares measured sea level with the sum of its causes. It tips a little more each year.", "Compare the climbing line with a second, freshly calibrated sensor. The gap appears."],
  ["No single day looked wrong. Only the comparison revealed it.", "The remaining misfit had other causes."], "E29", "Drift that misled climate research shows why a smooth line is not a safe line.", "S")
E("E30", "Japan Meteorological Agency (JMA)", "Lessons learned from the tsunami disaster and improvements in JMA's tsunami warning", 2013, "official report", "https://www.data.jma.go.jp/eqev/data/en/tsunami/LessonsLearned_Improvements_brochure.pdf",
  "the waveforms were saturated at most of the broad-band seismometers deployed in Japan due to the strong shaking", "In March 2011 most broad-band seismometers in Japan saturated. JMA could not calculate the better magnitude within 15 minutes and could not use it to update the tsunami warning.", "Brochure read. The first estimate was 7.9; the first warning also had other limits.")
why("ceiling-stamp", "4.2.6", "why-saturation", "Why learn about saturation? The 2011 earthquake was too strong for the sensors.",
  ["Japan, 2011: the first magnitude estimate was 7.9. It was too low.", "Most broad-band seismometers saturated, so the better value was not ready within 15 minutes.", "Learn it because sensors can fail when needed most."], ["Sensor limit", "Ground motion"],
  "A map strip with several seismometers and one trace with an upper and a lower limit line.",
  ["Send a shock wave past the sensors. The first estimate 7.9 appears on a card.", "The trace grows, hits the limit lines and stays flat. The card for the better estimate stays empty while a clock runs to 15 minutes.", "Draw the true motion as a dashed line beyond the limits. The missing part becomes visible."],
  ["The agency lists this as one of several problems and changed its system afterwards.", "People may have waited because the first forecast was too low."], "E30", "Saturation at the worst possible moment, documented by the agency itself.", "S")
E("E31", "NASA Jet Propulsion Laboratory", "Surviving an In-Flight Anomaly: What Happened on Ingenuity's Sixth Flight", 2021, "official page", "https://science.nasa.gov/missions/mars-2020-perseverance/ingenuity-helicopter/surviving-an-in-flight-anomaly-what-happened-on-ingenuitys-sixth-flight/",
  "it resulted in all later navigation images being delivered with inaccurate timestamps", "One navigation image was lost on the sixth flight of the Mars helicopter. All later images carried wrong time stamps and the helicopter swung by more than 20 degrees. It landed safely about 5 m from the target.", "Page read. The fault was a lost image and wrong time stamps; we use it to show that sample times matter.")
why("irregular-interval", "4.2.7", "why-irregular-times", "Why check sample times? One lost image made a Mars helicopter swing.",
  ["Ingenuity, sixth flight: one camera image was lost.", "All later images carried wrong time stamps. The helicopter tilted by more than 20°.", "Learn it because a right value at a wrong time is wrong."], ["Image time", "Stated time"],
  "A helicopter above a row of numbered image cards on a time axis.",
  ["Images arrive at an even beat. The helicopter flies level. One card drops out of the row.", "All following cards slide one place too early. The helicopter corrects errors that do not exist and swings from side to side.", "Compare the stated time with the true time under each card. The constant gap lights up."],
  ["It landed safely, about 5 metres from the target.", "The pictures themselves were fine. Only their times were wrong."], "E31", "Time stamps are easy to ignore until a machine acts on them.", "H")

# ================= 4.3
E("E32", "Kevin Cowtan, University of York, on Cowtan and Way", "Coverage bias in the HadCRUT4 temperature record: background", 2013, "paper background page", "https://www-users.york.ac.uk/~kdc3/papers/coverage2013/background.html",
  "surface temperatures have been warming two and a half times faster than Met Office estimates over the past 16 years", "One global temperature record covered about 5/6 of the planet and missed most of the Arctic. Filling the gaps gave a trend two and a half times higher for 16 years.", "Authors' own page read. The period is 1997 to 2012; newer records treat the gap differently.")
why("missing-peak", "4.3.1", "why-mark-gaps", "Why mark the gaps first? The fastest-warming region was the one left out.",
  ["A global temperature record covered about 5/6 of the planet.", "The Arctic was missing. With it, warming over 16 years was 2.5 times faster.", "Learn it because where data are missing matters."], ["Covered", "Not covered", "Trend"],
  "A globe seen from above the pole, blue where data exist and hollow in the Arctic. Two trend arrows beside it.",
  ["Turn the globe. Five parts of six are blue and an average arrow rises slowly.", "Fill the hollow Arctic with warm colours. A second arrow rises 2.5 times as steeply.", "Return to the hollow map. Put a border around every gap before the average is calculated."],
  ["The study was published in 2013 and covers 1997 to 2012.", "Our motor gap is small, but it sits near the peak. That is the same problem."], "E32", "Moves attention from how many values are missing to where they are missing.", "V")
E("E33", "Little and colleagues, New England Journal of Medicine", "The Prevention and Treatment of Missing Data in Clinical Trials", 2012, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3771340/",
  "We do not recommend them, since their validity hinges on assumptions that are often unrealistic", "Carrying the last observation forward is common in clinical trials because it is simple. The expert panel does not recommend it, because patients may change after they leave.", "Full text section read. Panel of the US National Research Council.")
why("forward-value", "4.3.2", "why-forward-backward", "Why learn forward fill? It is common, and medical experts warn about it.",
  ["Patients leave a drug study early. Their last value is copied to the end.", "It is simple and popular. Experts do not recommend it: patients can change.", "Learn it to know when a copy is safe."], ["Last value", "Copied", "Possible path"],
  "A health score over six visits. The patient leaves after visit three.",
  ["Plot three visits. The patient leaves and a copied line continues flat to visit six.", "A dashed line shows how the health may really have changed. The two ends move apart.", "Swap the patient for a door sensor that stays closed. Here the flat copy fits."],
  ["The assumption is that nothing changes during the gap.", "For a switch or a setting this is often true. For health it is often not."], "E33", "Students meet this method everywhere, so they need its assumption more than its recipe.", "S")
picture("forward-value", "4.3.2", "scoreboard", "A scoreboard shows the last score until a new one arrives.", "fill-gap", ["Last score", "New score"], "Copying the last value works while nothing changes. It hides every change in between.",
  "A sports scoreboard showing 2 : 1 above a covered playing field.",
  ["The score stands at 2 : 1. A curtain closes in front of the field.", "Time runs on the clock. The board still shows 2 : 1, although a cheer is heard behind the curtain.", "Open the curtain. The board jumps to 3 : 1."],
  ["The old score was the best information we had.", "Backward fill is the opposite: we would write the new score into the past."], "Forward fill had only a shared picture; the scoreboard shows its assumption.")
E("E34", "Oak Ridge National Laboratory", "Five years of meteorological surface data at Oak Ridge Reserve in Tennessee", 2025, "paper", "https://arxiv.org/pdf/2502.05191",
  "we used linear interpolation to fill small gaps within a 3-hour or smaller window", "Oak Ridge National Laboratory fills gaps of up to 3 hours in its weather records with linear interpolation, and notes that solar radiation is not well suited to it because clouds cause sudden jumps.", "Data paper (preprint) read. Larger gaps were treated differently.")
why("straight-fill", "4.3.3", "why-interpolation", "Why learn linear interpolation? A US laboratory fills short weather gaps with it.",
  ["Oak Ridge weather towers: small gaps, up to 3 hours, get a straight line.", "Solar radiation is not well suited: clouds cause sudden jumps.", "Learn it to use the simplest method where it fits."], ["Temperature", "Solar radiation"],
  "Two weather traces under each other with a gap of three hours in both.",
  ["Draw the smooth temperature trace. A straight line closes its gap.", "Do the same for the solar trace. Reveal the hidden values: they jump away from the line.", "Set a tick on the temperature gap and a question mark on the solar gap."],
  ["The authors tested two methods and compared their errors.", "The method did not change. The signal decided."], "E34", "Shows the method in professional use, together with its limit.", "S")
E("E35", "Stef van Buuren", "Flexible Imputation of Missing Data, section 1.3.3", 2018, "book", "https://stefvanbuuren.name/fimd/sec-simplesolutions.html",
  "Mean imputation distorts the distribution in several ways", "Filling missing ozone values with the mean reduced the SD from 33 to 28.7.", "Online edition of the book read.")
why("centre-copy", "4.3.4", "why-mean-fill", "Why learn mean and median filling? The quick fix shrinks the spread.",
  ["Ozone readings had gaps. Each gap got the mean.", "The SD fell from 33 to 28.7. The data look calmer than they were.", "Learn it because you will see it often and should know its price."], ["Measured", "Filled", "SD"],
  "Ozone dots spread over a vertical scale with a mean line. A width bracket shows the SD.",
  ["Drop the measured dots at their heights. Hollow slots stay open between them.", "Place an identical dot on the mean line in each slot. The bracket shrinks from 33 to 28.7.", "Colour the filled dots differently. They form a stripe that no sensor ever measured."],
  ["The mean itself does not change. That is why nobody notices.", "The book calls it a quick fix."], "E35", "The damage is invisible in the mean and visible in the SD that students just learned.", "G")
picture("centre-copy", "4.3.4", "absent-student", "The class average does not tell what the absent student knows.", "fill-gap", ["Class average", "Absent"], "A mean or median is a typical value. It is not the missing value.",
  "Six marks on a classroom board and one empty chair.",
  ["Students place their marks on the board, some high and some low.", "One chair is empty. The teacher writes the class average beside the name.", "The student returns and shows the real mark, far from the average. Both numbers stay visible."],
  ["The average is fair for the class, not for the person.", "The same happens when a mean replaces a peak."], "The centre value needs a picture that shows why it can be typical and still wrong.")
E("E36", "NOAA Global Monitoring Laboratory", "Mauna Loa CO2 monthly mean data, file header", "undated", "official data file", "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt",
  "Observations starting from December 2022 to July 4, 2023 are from a site at the Maunakea Observatories", "A volcanic eruption stopped the CO2 record of Mauna Loa on 29 November 2022. Until July 2023 the values come from a second site about 21 miles north.", "Header of the data file read. That NOAA preferred measuring over filling is our reading, not a quote.")
why("noon-gap", "4.3.5", "why-fill-limits", "Why learn the limits of filling? NOAA measured elsewhere during a long gap.",
  ["November 2022: a volcano stopped the CO₂ record at Mauna Loa.", "Until July 2023 the values came from a second site, 21 miles away.", "Learn it because no method recovers what nobody measured."], ["Mauna Loa", "Maunakea"],
  "Two mountains with a measuring station each. A rising wavy CO₂ curve below.",
  ["The curve grows with its yearly wave. Lava cuts the line to the first station and the curve stops.", "The second mountain lights up. New points in another colour continue the curve.", "Mark the borrowed part with a bracket and the name of its site."],
  ["Single missing months in this file are interpolated and marked.", "For more than seven months they used real measurements from another place."], "E36", "The best answer to a long gap was another measurement, which sets the limit of all filling methods.", "S")
E("E37", "Task Force of the European Society of Cardiology", "Heart rate variability: standards of measurement", 1996, "standard", "https://web.archive.org/web/2018/https://www.escardio.org/static_file/Escardio/Guidelines/Scientific-Statements/guidelines-Heart-Rate-Variability-FT-1996.pdf",
  "which is an irregularly time-sampled signal", "The series of times between heartbeats is irregularly sampled. For some analyses the standard uses a regularly sampled interpolation of it.", "Guideline text read in the web archive copy.")
why("time-grid-analogy", "4.3.6", "why-regular-grid", "Why use a regular time grid? A heart does not beat to a sampling clock.",
  ["One heartbeat gives one value, so the values come at uneven times.", "The medical standard describes regular resampling before a frequency analysis.", "Learn it because many methods expect equal steps."], ["Heartbeats", "Regular grid"],
  "A heart above two time axes. The upper one is for beats, the lower one has equal ticks.",
  ["Each beat drops a dot on the upper axis. The distances between the dots differ.", "A curve joins the dots. At each equal tick of the lower axis a new dot is read from the curve.", "Pass both rows under a comb with equal teeth. Only the lower row fits."],
  ["Frequency analysis follows in Part 6.", "The new dots are estimates. The original beats stay in the file."], "E37", "A signal that is irregular by nature, so the need is obvious.", "S")

# ================= 4.4
E("E38", "Drew and colleagues, PLOS ONE", "Insights into the Problem of Alarm Fatigue with Physiologic Monitor Devices", 2014, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC4206416/",
  "88.8% of the 12,671 annotated arrhythmia alarms were false positives", "In intensive care, 88.8% of 12,671 checked heart rhythm alarms were false. Inappropriate alarm settings were one of the causes.", "Abstract and results read. 461 patients, 31 days, one hospital.")
why("threshold", "4.4.1", "why-thresholds", "Why learn to set a threshold? In one hospital, 9 of 10 checked alarms were false.",
  ["Intensive care: 12,671 heart rhythm alarms were checked.", "88.8% were false. Unsuitable alarm settings were one cause.", "Learn it because a bad limit teaches people to ignore alarms."], ["Alarm limit", "False", "True"],
  "A bedside monitor with a movable limit line. A nurse station with a row of ten lamps.",
  ["The trace crosses the limit again and again. A lamp lights each time.", "Mark nine of the ten lamps grey for false. Only one stays red.", "Move the limit away from the normal range. Most lamps go dark and the true one stays lit."],
  ["The study counted 187 audible alarms per bed and day.", "A higher limit can also miss a true event. We return to this."], "E38", "The threshold is the simplest rule, and its effect on people is easy to see.", "I")
E("E39", "Freedman and colleagues, US Centers for Disease Control and Prevention", "The prevalence and validity of high, biologically implausible values among 8.8 million children", 2015, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC4846478/",
  "Many of the extremely high values of body size currently flagged as BIVs are unlikely to be errors", "Health agencies flag children's weights and heights by z-score limits. Of 8.8 million children, 2.7% of the measurements were flagged. Many of the very high values were probably correct.", "Abstract and methods read. The z-scores are a modified version for children's growth.")
why("standard-distance", "4.4.2", "why-z-score", "Why learn the z-score? It checks the measurements of 8.8 million children.",
  ["A weight is judged against children of the same age, in z-scores.", "2.7% of measurements were flagged. Many very high ones were probably correct.", "Learn it to compare values fairly, and to doubt the flag."], ["Typical", "Flagged"],
  "A bell-shaped crowd of small figures over a z-axis. Limit marks far left and far right.",
  ["Children of one age line up by weight and form a hill. The axis below changes from kilograms to z.", "Colour the few figures beyond the limits. They stand mostly on the right.", "Weigh one flagged child a second time. The value is the same, so its flag changes to a question mark."],
  ["The same weight can be normal at four years and extreme at two.", "A z-score says unusual. It never says wrong."], "E39", "A public health use at large scale that also shows the limit of the rule.", "V")
E("E40", "US Centers for Medicare and Medicaid Services", "42 CFR 422.162, definition of Tukey outer fence outliers", "undated", "regulation", "https://www.ecfr.gov/current/title-42/chapter-IV/subchapter-B/part-422/subpart-D/section-422.162",
  "third quartile + 3.0 × (third quartile−first quartile)", "US regulation defines outliers in the quality scores of health plans with quartile fences at 3 times the IQR. They are removed before the star ratings are set, from October 2023.", "Definition read in the eCFR. The start date comes from section 422.166, seen only in a search extract, so it is not on the slide.")
why("parcel-ranks", "4.4.3", "why-iqr", "Why learn the IQR? A US regulation uses it to rate health plans.",
  ["The rule defines outliers: beyond a quartile by more than 3 × IQR.", "A few extreme scores then cannot shift the star ratings.", "Learn it because extreme values barely move the IQR."], ["Scores", "Fence", "Star limits"],
  "A row of score dots with a box around the middle half and two outer fences. Star limits below.",
  ["Drop the scores on the line. A box closes around the middle half and the fences unfold at three box widths.", "Two very low dots lie outside the fence. They step back, and the star limits below hold still.", "Push an outer dot further away. The box does not change its width."],
  ["We will use 1.5 times the IQR, the usual inner fence. The law uses 3.", "Money for the plans depends on these ratings."], "E40", "A formula from this lecture stands in a law.", "G")
E("E41", "Leonardi and colleagues, Worcester Polytechnic Institute", "Outlier Detection and Removal Signal Processing for Wearable Transcutaneous Oxygen Sensor (IEEE MIT URTC 2023)", 2023, "paper", "https://par.nsf.gov/servlets/purl/10621526",
  "yielded the best results while maintaining the integrity of", "For a wearable skin oxygen sensor, several outlier filters were compared. The Hampel filter gave the best results while keeping the integrity of the data.", "Paper read. Small student-led conference study with one device.")
why("median-distance", "4.4.4", "why-hampel", "Why learn the Hampel filter? It cleaned a wearable oxygen sensor best.",
  ["Air leaking under a skin sensor caused false readings.", "Researchers compared several filters. Hampel gave the best results and kept the data intact.", "Learn it because it compares each point with its neighbours."], ["Skin sensor", "Air leak"],
  "A wrist with a small sensor patch and its trace below.",
  ["Lift one edge of the patch. Air enters and the trace drops sharply.", "Send three filters over the trace one after another. Two leave a dent or bend the good part. The third removes the dent only.", "Zoom in on the third filter. Its window holds one point and the neighbours on both sides."],
  ["It is one study with one device.", "The two parts of the filter, median and MAD, come next."], "E41", "A direct comparison in which the method of this section won.", "S")
picture("local-median", "4.4.4", "queue-neighbours", "A tall child stands out among children, not among adults.", "distance-rules", ["Neighbours", "Whole street"], "Compare a value with its neighbours. The same value can be normal in one place and strange in another.",
  "A street with a school class on the left and a group of adults on the right, all in one long row.",
  ["Walk a frame of five people along the row of children. All heights are similar.", "The frame reaches one adult between the children. The height bar jumps far above the four neighbours.", "The frame continues to the adults. The same height is ordinary there."],
  ["The frame is the sliding window.", "A single limit for the whole street would have missed this."], "The local comparison is the new idea of the Hampel filter and had no picture.")
E("E42", "University of Cambridge, interview with Jocelyn Bell Burnell", "Journeys of discovery: pulsars", "undated", "official page", "https://www.cam.ac.uk/stories/journeysofdiscovery-pulsars",
  "it was only occupying a quarter inch of space on the charts", "In 1967 a small, unusual mark took up about one part in 10 million of the telescope charts. It was not interference: it was the first pulsar.", "Interview page read.")
why("repair", "4.4.5", "why-error-or-event", "Why separate errors from events? A tiny odd mark was the first pulsar.",
  ["1967: Jocelyn Bell saw a strange mark on a telescope chart.", "It took up one part in 10 million of the charts. It returned with the same stars.", "Learn it because a deleted outlier can be a discovery."], ["Interference", "Pulsar"],
  "A long paper chart with several marks. A star map above it.",
  ["Unroll the chart. Marks from cars and motors appear at random places, and one small mark stands out.", "Unroll the chart of another night. The random marks have moved. The small one sits below the same stars.", "Enlarge the small mark. It becomes a row of pulses, one and a third seconds apart."],
  ["She labelled it LGM, for Little Green Men, as a joke.", "Repeating at the same place of the sky was the test that separated it from interference."], "E42", "A discovery that a cleaning rule would have deleted.", "S")

# ================= 4.5
E("E43", "BEA, French accident investigation bureau", "Serious incident to the Airbus A320 registered 9H-EMU, 23 May 2022, Paris Charles de Gaulle", "undated", "investigation report", "https://bea.aero/en/investigation-reports/notified-events/detail/serious-incident-to-the-airbus-a320-registered-9h-emu-operated-by-airhub-on-23-05-2022-at-paris-charles-de-gaulle-ad/",
  "a vertical profile that was parallel to but around 280 ft (85 m) below the published vertical profile", "An altimeter setting that was 10 hPa too high put a whole approach about 85 m too low. The aircraft came close to the ground.", "BEA page with the summary of the final report read.")
why("tare", "4.5.1", "why-constant-error", "Why learn constant baseline errors? A wrong zero put a plane 85 m too low.",
  ["Paris, 2022: the crew received a pressure setting 10 hPa too high.", "The whole approach ran parallel to the correct path, but 85 m lower.", "Learn it because a parallel shift looks normal."], ["Correct path", "Flown path", "85 m"],
  "A sloping approach path to a runway in black and a small aircraft with its own path in amber.",
  ["Turn the pressure knob to 1011 instead of 1001. The two numbers appear beside it.", "Let the aircraft descend. Its amber path has the same slope as the black one and stays 85 m below it all the way.", "Turn the knob back. The amber path moves up as one piece onto the black one."],
  ["The crew had no view of the ground because of a rain shower.", "The slope was perfect. Only the zero was wrong."], "E43", "A pure offset in a real descent: same shape, wrong level.", "S")
E("E44", "Kleinherenbrink, Riva and Scharroo, Scientific Reports", "A revised acceleration rate from the altimetry-derived global mean sea level record", 2019, "paper", "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6662663/",
  "the tide-gauge validation revealed a U-shaped drift in TOPEX sea surface heights", "The first satellite of the sea level record had a U-shaped drift, found by comparison with tide gauges. The treatment of the error changes the estimated acceleration of sea level rise.", "Introduction and discussion read. Experts still discuss the size of the correction.")
why("curvature", "4.5.2", "why-drift-shape", "Why learn linear and nonlinear drift? A satellite’s error had the shape of a U.",
  ["TOPEX measured sea level from space. Tide gauges showed its error.", "The drift was U-shaped, so no straight line can describe it.", "Learn it because the wrong shape changes the conclusion."], ["Satellite error", "Straight line", "Year"],
  "A satellite above the sea, a tide gauge at the coast and an error plot over some years.",
  ["Compare the satellite with the tide gauge year after year. Each difference becomes a point.", "The points form a U. A straight line is laid through them and leaves large gaps at the ends and in the middle.", "Bend the line until it follows the U. The gaps close."],
  ["The study shows that the correction affects the estimated acceleration of sea level rise.", "Only the independent tide gauges made the shape visible."], "E44", "The shape of a drift had consequences for a much discussed number.", "S")
E("E45", "Lenis and colleagues, Computational and Mathematical Methods in Medicine", "Comparison of Baseline Wander Removal Techniques considering the Preservation of ST Changes in the Ischemic ECG", 2017, "paper", "https://pmc.ncbi.nlm.nih.gov/articles/PMC5361052/",
  "even minor fluctuations in baseline can lead to the decision if a patient is classified as STEMI or non-STEMI", "Diagnosis of a heart attack rests on small changes in one part of the ECG. Even minor baseline fluctuations can change the classification. All tested removal methods were better than no removal.", "Full text read. A simulation study. The methods are filters and other estimates of the baseline; we show the subtraction only.")
why("baseline-level", "4.5.3", "why-baseline-subtraction", "Why learn baseline subtraction? A moving ECG line can change a diagnosis.",
  ["Doctors look for small shifts in one part of the ECG, the ST segment.", "Even minor baseline changes can alter the heart attack class.", "Learn it to bring the line back before anyone judges it."], ["ST segment", "Baseline", "Limit"],
  "Three heartbeats on a baseline. A limit line lies just above the ST segment.",
  ["Draw three heartbeats on a level baseline. The ST segment stays below the limit line.", "The baseline rises slowly with the breath. The ST segment of the third beat crosses the limit although the heart has not changed.", "Subtract the baseline. The three beats return to one level and the ST segment falls below the limit."],
  ["In the study every tested method was better than leaving the baseline as it was.", "The study also shows that each method changes the ST segment a little."], "E45", "The lecturer's own example: subtraction decides what a doctor sees.", "S")
E("E46", "NASA, WMAP mission", "Tests of Big Bang: the cosmic microwave background", "undated", "official page", "https://wmap.gsfc.nasa.gov/universe/bb_cosmo_fluct.html",
  "one part of the sky has a temperature of 2.7251° Kelvin", "The oldest light in the universe is almost equally warm everywhere, for example 2.7251 K in one part of the sky and 2.7249 K in another. The tiny differences carry the information about the early universe.", "Page read. The subtraction of the mean 2.7250 K is our calculation from the two values.")
why("mean-removal", "4.5.4", "why-mean-removal", "Why remove the mean? The young universe hides in the fourth decimal.",
  ["Oldest light in the sky: 2.7251 K here, 2.7249 K there.", "Minus the mean 2.7250 K: +0.0001 and −0.0001 K.", "Learn it because a large constant can hide a small, important change."], ["Mean", "Difference"],
  "An oval sky map in one even colour. A tall bar of 2.7250 beside it with a tiny rough top.",
  ["Show the sky map in one flat colour. Two points are measured, and their bars look equal.", "Cut the common part of 2.7250 from both bars. Two tiny steps remain, one up and one down.", "Stretch the colour scale over the small differences. The flat map turns into a pattern of warm and cold spots."],
  ["NASA says these spots later grew into galaxies.", "Nothing was added. Only the common part was removed."], "E46", "The largest possible example of a useful small change on a large constant.", "V")
picture("mean-removal", "4.5.4", "boat-waves", "On a boat, you feel the waves and not the depth of the sea.", "fixed-baseline", ["Average level", "Wave"], "Take away the average level and only the movement around it remains.",
  "A small boat on a deep sea in cross-section. A ruler reaches from the sea floor to the boat.",
  ["The ruler shows the full depth. The boat moves up and down by a very small part of it.", "Draw a line at the average water level and lift the ruler up to it, so that zero lies on this line.", "The scale now shows only the wave: a little above and a little below zero."],
  ["The depth is still there. We only chose a new zero.", "Do not do this when the depth is the question."], "Mean removal is a choice of zero, which the tare picture does not show.")
E("E47", "Hippke and colleagues, Astronomical Journal", "Wotan: Comprehensive time-series de-trending in Python", 2019, "paper", "https://arxiv.org/abs/1906.00966",
  "The detection of transiting exoplanets in time-series photometry requires the removal or modeling of instrumental and stellar noise", "To find a planet in front of its star, slow trends of the star and the instrument must be removed while the short dip of the planet is kept.", "Abstract read.")
why("trend-subtraction", "4.5.5", "why-detrending", "Why learn detrending? It helps to find planets around other stars.",
  ["A planet passes its star and dims it a little, for a short time.", "The star and the telescope change slowly too. This must be removed, but the dip must stay.", "Learn it to separate slow from short changes."], ["Star brightness", "Trend", "Planet"],
  "A star with a small dark planet. Its brightness curve below, sloping and with three tiny dips.",
  ["Move the planet across the star. A tiny dip appears in a curve that also bends slowly.", "Lay a smooth trend line along the curve and subtract it. The curve becomes flat and three dips stand at equal distances.", "Now follow the curve too closely with the line. The dips vanish together with the trend."],
  ["The abstract names the difficulty: removing the trend while preserving the planet.", "The same balance returns with our room temperature."], "E47", "Detrending as the step that makes a discovery possible, and that can destroy it.", "S")
E("E48", "Barker and colleagues, Journal of Atmospheric and Oceanic Technology", "Pressure Sensor Drifts in Argo and Their Impacts", 2011, "paper", "https://nora.nerc.ac.uk/id/eprint/526028/",
  "Only about 57% of the APEX float profiles (or ~38% Argo profiles) can be corrected", "Ocean floats check their pressure sensor at the surface, where it should read zero. The surface value is used as a correction. Only about 57% of the profiles of one float type could be corrected.", "Abstract read, with the Argo programme page https://argo.ucsd.edu/?p=3349 on the surface pressure and on offsets of over 10 dbar in a few floats.")
why("offset-result", "4.5.6", "why-offset-correction", "Why learn offset correction? Ocean floats check their zero at the surface.",
  ["A float dives and surfaces. At the surface its pressure should read zero.", "The surface error is subtracted. One type allowed this for only 57% of its records.", "Learn it because a stored zero check saves the data."], ["Surface zero", "Raw", "Corrected"],
  "An ocean cross-section with a float, a surface line and a pressure scale.",
  ["The float rises to the surface. Its pointer stops slightly above zero, and the small error is written on a card.", "Subtract the card from every reading of the dive. The whole amber profile moves onto the blue one.", "A second float has no card. Its profile stays amber and gets a flag."],
  ["Some floats had cut negative values to zero, so their error was lost for ever.", "The Lion Air case had no such check. Here the check is part of the design."], "E48", "Shows the routine that prevents the accident of the opening.", "S")

# ================= 4.6
E("E49", "US Environmental Protection Agency", "Technical Assistance Document for the Reporting of Daily Air Quality", 2026, "official document", "https://document.airnow.gov/technical-assistance-document-for-the-reporting-of-daily-air-quailty.pdf",
  "find the two breakpoints that contain the concentration", "The US Air Quality Index maps the concentrations of different pollutants, with different units, to one index. Between two breakpoints it uses the min-max formula.", "Edition of May 2026 read, Equation 1. The formula is applied piece by piece, not once for the whole range.")
why("range-map", "4.6.1", "why-min-max", "Why learn min-max scaling? Your air quality app uses the same formula.",
  ["Ozone in ppm and dust in µg/m³ cannot be compared directly.", "The US index maps each pollutant between fixed limits onto one scale, 0 to 500.", "Learn it to put different sensors on one scale."], ["Ozone", "Dust", "Index"],
  "Two rulers with different units and one index scale with coloured zones between them.",
  ["Put a marker on the ozone ruler and one on the dust ruler. Their numbers have nothing in common.", "Stretch each ruler between its limits until its ends meet the ends of the index zone. The markers now stand on one scale.", "Move one marker. The higher of the two gives the colour in the app."],
  ["The index does this in pieces, one for each colour zone.", "The limits come from health rules, not from the data of the day. We will need this point later."], "E49", "Students see the result of this formula on their phones.", "G")
E("E50", "National Center for Atmospheric Research (NCAR), Climate Data Guide", "Standardized Precipitation Index (SPI)", "undated", "official page", "https://climatedataguide.ucar.edu/climate-data/standardized-precipitation-index-spi",
  "The SPI can be compared across regions with markedly different climates", "The drought index SPI tells by how many standard deviations rainfall differs from its long-term mean, so wet and dry regions can be compared.", "Page read. SPI first fits a distribution to the rainfall and transforms it; our slide shows the simple idea.")
why("standardise", "4.6.2", "why-standardise", "Why learn standardisation? It compares drought in a desert and a rainforest.",
  ["100 mm of rain is a lot in a desert and little in a rainforest.", "The drought index counts standard deviations from the local mean.", "Learn it to compare signals with different levels and spreads."], ["Desert", "Rainforest", "z"],
  "Two rain gauges with very different normal levels. One common z-axis below.",
  ["Pour the same amount of rain into both gauges. It overflows the desert mark and hardly reaches the rainforest mark.", "Turn each gauge into a distance from its own mean, measured in its own SD.", "Place both on the z-axis. The desert stands far on the wet side and the rainforest on the dry side."],
  ["The real index first adjusts the shape of the rainfall data.", "The 100 mm are our example. The idea is from the index."], "E50", "The same formula as in topic 5, with a different purpose: comparison instead of flagging.", "V")
E("E51", "US Geological Survey", "How do I use a scale factor with Landsat Level-2 science products?", "undated", "official page", "https://www.usgs.gov/faqs/how-do-i-use-a-scale-factor-landsat-level-2-science-products",
  "The scale factor should be applied to each pixel and then the offset added", "Landsat satellite images store surface reflectance as whole numbers. Reflectance = number × 0.0000275 − 0.2.", "Page read, Collection 2 values. The pixel 18 000 is our example: 0.495 − 0.2 = 0.295.")
why("amplitude-gain", "4.6.3", "why-amplitude-scaling", "Why learn amplitude scaling? Satellite images arrive as plain whole numbers.",
  ["Landsat stores reflectance as whole numbers to save space.", "Reflectance = 0.0000275 × number − 0.2. Pixel 18,000 gives 0.295.", "Learn it because stored numbers often need a factor first."], ["Stored number", "Reflectance"],
  "A satellite above a field. One pixel of its image is enlarged and carries the number 18 000.",
  ["The satellite sends one pixel. The card shows 18,000, which is no physical value.", "Pass the card through a gate with the factor, then through a gate with the offset. It leaves as 0.295.", "Send a whole row of pixels through the gates. The pattern stays and only the scale changes."],
  ["0.295 means that the field reflects about 30% of the light.", "The factor stands in the documentation. Without it the data are useless."], "E51", "Scaling as a step that every user of real sensor files meets.", "V")
o = L[at("orbiter-units")]; L.remove(o)
o.update(kind="why", headline="Why learn unit conversion? A forgotten one cost a Mars orbiter.", remember="", stage="Understand", rationale="A documented loss caused by the simplest step of this topic. Moved before the definition, so it is the reason to learn it.")
o["text"][2] = "Report: units. Learn it because both numbers look right."; o["animation"][-1] = o["animation"][-1].replace(" [Remember]", "")
o["talk"].append("A number without its unit is not a measurement. Check the unit at every handover of data.")
L.insert(at("unit-change"), o)
E("E52", "de Amorim and colleagues", "The choice of scaling technique matters for classification performance", 2022, "paper", "https://arxiv.org/abs/2212.12343",
  "choosing an inadequate technique can be more detrimental to classification performance than not scaling the data at all", "In a comparison of scaling methods, the wrong method could be worse for a classifier than no scaling.", "Abstract read.")
why("choose-scale", "4.6.5", "why-choose-scaling", "Why learn to choose? The wrong scaling can be worse than none.",
  ["Researchers compared scaling methods for AI classifiers.", "Best and worst often differed clearly. A poor choice could be worse than no scaling.", "Learn it because the choice is part of the result."], ["No scaling", "Poor choice", "Good choice"],
  "Three identical data cards in front of three gates and an empty score panel. No numbers on the bars.",
  ["Send the same data through three gates: none, method A and method B.", "The score bars grow. One ends below the bar without scaling and one above it.", "Swap in other data. The order of the bars changes and the question returns to the gates."],
  ["The bars show an order only. The paper has the numbers for each data set.", "So we need questions for choosing. The next slide gives them."], "E52", "Turns the list of methods into a decision with consequences.", "I")
E("E53", "Menne and Williams, NOAA, Journal of Climate", "Homogenization of Temperature Series via Pairwise Comparisons", 2009, "paper", "https://ncei.noaa.gov/pub/data/ushcn/papers/menne-williams2009.pdf",
  "relocation, replacement, or recalibration of an instrument, for example, can lead to an abrupt shift", "Moving or replacing a weather instrument can cause a sudden shift that is unrelated to climate. NOAA software finds such changepoints by comparing neighbouring stations.", "First pages read. The quote is joined from a two-column page. NOAA adjusts the shift; splitting the record is the first step we teach.")
why("changepoint-analogy", "4.6.6", "why-changepoint", "Why learn to find a changepoint? Moving a thermometer can look like climate change.",
  ["A weather station is moved. Its record jumps at once.", "The climate did not change. NOAA compares neighbouring stations to find such jumps.", "Learn it so that you do not average two different states."], ["Station", "Neighbour", "Move"],
  "A weather station beside a building and a neighbouring station in a field. Two temperature lines below.",
  ["Both lines run in parallel. A truck moves the first station into the open field and its line drops by a step.", "Subtract the neighbour from the station. The weather disappears and the step stands alone.", "Cut the record at the step. Each part gets its own mean."],
  ["The jump can hide a real trend or create a false one.", "Detecting changepoints in detail belongs to a later part."], "E53", "A national agency needs this step before it can say anything about a trend.", "S")

# ================= 4.7
E("E54", "Napoly and colleagues, Frontiers in Earth Science", "Development and Application of a Statistically-Based Quality Control for Crowdsourced Air Temperature Data", 2018, "paper", "https://www.frontiersin.org/articles/10.3389/feart.2018.00118/full",
  "the most critical issue is found to be the quality of data from such networks", "Private weather stations are used to study cities. After the main quality checks about 82% of the readings from Berlin and Toulouse remained. Common errors: stations placed indoors or in the sun.", "Text and Table 2 read: level M4 82.21% and 81.45%.")
why("air-sensor-case", "4.7.1", "why-iot-cleaning", "Why clean IoT data? Some home weather stations measure the living room.",
  ["Thousands of private stations could map the heat of a city.", "Some stand indoors or in the sun. After the main checks, about 82% of readings remained in Berlin.", "Learn it because cheap sensors come without a supervisor."], ["Outdoors", "Indoors", "In the sun"],
  "A city map with many small house icons, each with a thermometer.",
  ["Light up the stations over the map. A few show warm values in the middle of a winter night.", "Look into one house: the sensor stands on a shelf. Look at another: it hangs in the sun. Grey them out until about 82 of 100 remain.", "The temperature map becomes smooth, warmer in the centre than outside."],
  ["The check needs no official station. It compares the many stations with each other.", "The winter night in the animation is our illustration."], "E54", "The problem with IoT networks is placement and care, not electronics.", "V")
E("E55", "Maimone, Cheng and Matthies, NASA Jet Propulsion Laboratory", "Two Years of Visual Odometry on the Mars Exploration Rovers", 2007, "paper", "https://robotics.jpl.nasa.gov/media/documents/rob-06-0081.R4.pdf",
  "successfully detected slip ratios as high as 125%", "Mars rovers estimated their position from wheel turns. On slopes and sand the wheels slip, so camera images were used to correct the estimate. Slip up to 125% was detected.", "Author manuscript read.")
why("mars-lander-case", "4.7.2", "why-robot-sensors", "Why correct robot sensors? A Mars rover’s wheels can turn without moving it.",
  ["The rover counts wheel turns to know its position.", "On sand and slopes the wheels slip. Camera images corrected the estimate.", "Learn it because a robot acts on what it measures."], ["Wheel count", "Camera", "True position"],
  "A rover on a sandy slope. A ruler along the slope with two markers.",
  ["The wheels turn and the counter runs. The amber marker moves up the slope while the rover hardly moves.", "Two camera pictures show the same rock. Its shift gives the real movement and the marker jumps back.", "Continue the drive. The rover now steers around a crater with the corrected position."],
  ["The slip detected went up to 125%, which means the rover even slid backwards.", "The wheel sensor was not broken. Its assumption was."], "E55", "An error that comes from the surroundings and not from the sensor itself.", "H")
E("E56", "Bent and colleagues, npj Digital Medicine", "Investigating sources of inaccuracy in wearable optical heart rate sensors", 2020, "paper", "https://www.nature.com/articles/s41746-020-0226-6",
  "absolute error during activity was, on average, 30% higher than during rest", "Heart rate errors of wrist devices were on average 30% higher during activity than at rest. The study found no significant difference across skin tones.", "Abstract and discussion read.")
why("wearable-missing-case", "4.7.3", "why-wearable-ai", "Why prepare wearable data for AI? The error grows when you move.",
  ["Wrist sensors were tested at rest and during activity.", "The heart rate error was on average 30% higher during activity.", "Learn it, or the AI may learn arm movement instead of the heart."], ["Rest", "Activity", "Error"],
  "A wrist with an optical sensor and two error bars without numbers on the axis.",
  ["The arm rests. Light enters the skin and returns with a clean pulse. A first error bar appears.", "The arm swings and the device shifts on the skin. The pulse is mixed with the swing, and the second bar is 30% taller.", "Both traces travel to an AI box. A question mark sits on the mixed one."],
  ["That an AI may learn the movement is our warning. The study measured the error only.", "This is the kind of data that students will use in projects."], "E56", "The data for an AI are worst exactly when the wearer does something interesting.", "S")
E("E57", "Japan Meteorological Agency (JMA)", "Notice on the cause of the earthquake early warnings of 1 August 2016 (in Japanese)", 2016, "official notice", "https://www.data.jma.go.jp/svd/eew/data/nc/oshirase/20160812.pdf",
  "観測点の電源部故障により、地震計（加速度センサー）の出力データに急激な変化を生じた", "On 1 August 2016 a failed power supply at a station caused sudden jumps in the seismometer data and early-warning forecasts were issued. JMA stopped using 15 stations of the same kind until a fix was ready.", "Japanese notice read and translated by us: 'a failure of the power supply unit of the station caused a sudden change in the output data of the seismometer (acceleration sensor)'. The agency could not prove the cause of the failure.")
why("solar-loss", "4.7.4", "why-monitoring", "Why make monitoring reliable? A broken power supply triggered earthquake alerts.",
  ["Japan, 1 August 2016: the power supply of one station failed.", "Its data jumped and alerts went out. The agency then switched off 15 stations at risk.", "Learn it because an automatic system believes its input."], ["Station", "Alert", "Ground"],
  "A seismometer on calm ground, a small power unit beside it and an alert tower.",
  ["The ground is still and the trace is flat. The power unit flickers and the trace jumps.", "The tower sends an alert although the ground has not moved. Fifteen stations of the same type are then switched off.", "Add a second station to the rule. The tower waits until both agree."],
  ["The last step is our suggestion for the animation. The notice does not describe the final fix.", "Switching stations off also has a price: a shallow quake nearby may be detected up to 4 seconds later."], "E57", "Closes the lecture with a system that acted alone on one faulty signal.", "H")
picture("fault-hunt", "4.1.6", "fruit-crate", "The label gives the weight. Only a look finds the bad apple.", "record-faults", ["Label", "Bad apple"], "A summary describes the whole. Look at the raw record to find single faults.",
  "A closed crate of apples with a label that shows weight and number.",
  ["Read the label on the closed crate. Weight and number are as ordered.", "Open the lid and move a lamp over the apples row by row.", "The lamp stops at one brown apple in the second row. The label has not changed."],
  ["The label is not wrong. It answers another question.", "The next slide does the same with a motor record."], "Visual inspection had no everyday picture.")

# ---- relevance of each item, as advice for trimming
KEEP, SHORT, TRIM = "Keep", "Keep, can be shorter", "First to trim"
b["item_relevance"] = {
 "4.1.1": [KEEP, "Map for all later faults."], "4.1.2": [KEEP, "Basic language of every measurement."], "4.1.3": [SHORT, "Builds on accuracy and precision."],
 "4.1.4": [KEEP, "Decides whether repeating helps."], "4.1.5": [KEEP, "Needed again for filtering in Part 7."], "4.1.6": [KEEP, "First step in every project."],
 "4.1.7": [SHORT, "Overview only; each step is taught elsewhere."], "4.1.8": [KEEP, "Mean, median and SD are used in topics 4 to 7."],
 "4.2.1": [KEEP, "Basis of section 4.3."], "4.2.2": [SHORT, "Simple idea, one slide is enough."], "4.2.3": [KEEP, "Common in real files and easy to miss."], "4.2.4": [KEEP, "Basis of section 4.4."],
 "4.2.5": [KEEP, "Basis of section 4.5."], "4.2.6": [KEEP, "Cannot be repaired later, so it must be recognised."], "4.2.7": [SHORT, "Overlaps with 4.3.6."],
 "4.3.1": [KEEP, "Without it all filling is blind."], "4.3.2": [KEEP, "Default method in many tools."], "4.3.3": [KEEP, "Most used method for short gaps."], "4.3.4": [SHORT, "Mainly a warning."],
 "4.3.5": [KEEP, "Supports learning outcome 3."], "4.3.6": [TRIM, "Added later; belongs partly to sampling in Part 2."],
 "4.4.1": [KEEP, "Simplest rule; basis of the others."], "4.4.2": [KEEP, "Most common rule."], "4.4.3": [KEEP, "Robust rule, box plots."], "4.4.4": [SHORT, "Most difficult rule of the lecture; needs time or can be shown only."], "4.4.5": [KEEP, "The central decision of the lecture."],
 "4.5.1": [KEEP, "Simplest baseline error."], "4.5.2": [KEEP, "Decides which correction fits."], "4.5.3": [SHORT, "Overlaps with 4.5.1 and 4.5.6: same calculation."], "4.5.4": [KEEP, "Needed before frequency analysis in Part 6."], "4.5.5": [KEEP, "Standard step before frequency analysis."], "4.5.6": [SHORT, "Overlaps with 4.5.1 and 4.5.3: same calculation."],
 "4.6.1": [KEEP, "Standard step for AI."], "4.6.2": [KEEP, "Standard step for AI."], "4.6.3": [SHORT, "Short calculation."], "4.6.4": [SHORT, "Known from school; the case carries it."], "4.6.5": [KEEP, "Supports learning outcome 2."], "4.6.6": [TRIM, "Added later as a first look; segmentation returns in Part 5."],
 "4.7.1": [KEEP, "Main application of the course."], "4.7.2": [SHORT, "One of the two robot cases is enough."], "4.7.3": [KEEP, "Close to student projects."], "4.7.4": [SHORT, "Three slides; the case or the solar example can go."]}

have = {s["id"] for s in L}
b["review"] += [dict(slide=s["id"], verdict="not reviewed", philosophy="", feedback="", decision="New", reason="Asked for by the lecturer: a separate reason to learn each subtopic." if s["kind"] == "why" else "A subtopic without its own everyday picture.")
                for s in L if s["id"] not in {r["slide"] for r in b["review"]}]
total = sum(float(s["minutes"]) for s in L)
b["plan_changes"][-1].update(proposed=f"The storyboard now holds {total:g} minutes. The lecturer trims it to 180; nothing was cut.", reason="Every subtopic has its own reason to learn it, as asked. The sheet Coverage gives advice for trimming.")
(W / "draft.json").write_text(json.dumps(b, ensure_ascii=False, indent=1), encoding="utf8")
(W / "evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf8")
print(len(L), "slides", total, "min")
