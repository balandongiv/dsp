import json
from pathlib import Path


topics = [
    ("Assess signal quality", ["Separate accuracy, precision and noise before choosing a repair."], ["4.1", "4.2"]),
    ("Find and fill gaps", ["A filled value is an estimate, not a recovered observation."], ["4.3"]),
    ("Investigate outliers", ["Flag first; replace only when independent evidence supports an error."], ["4.4"]),
    ("Correct the baseline", ["Remove a justified baseline while preserving possible real changes."], ["4.5"]),
    ("Scale and decide", ["Choose scaling for the task and preserve the original record."], ["4.6", "4.7"]),
]

slides = []
formats = ["D", "C", "S", "V", "G", "I", "H", "L", "P", "T", "M"]
signal = ("Teaching simulation: motor vibration x(t)=sin(2πt) m/s², sampled at 10 Hz for "
          "0–1 s inclusive; additive independent noise is zero in this illustration (seed 42 reserved); "
          "clean truth is x(t). Damage and repairs are specified on each slide.")


def add(topic, kind, concept, stage, headline, text, labels, visual, steps, refs,
        rationale, talk, data="illustration", evidence=None, minutes=2):
    slides.append({
        "id": f"{len(slides) + 1:02d}-{concept or kind}", "topic": topic, "kind": kind,
        "concept": concept, "stage": stage, "format": formats[len(slides) % len(formats)],
        "minutes": minutes, "headline": headline, "text": text, "labels": labels,
        "visual": visual, "animation": steps, "controls": "", "data": data,
        "rationale": rationale, "talk": talk, "plan_refs": refs, "evidence": evidence or [],
    })


def outline(n):
    name, take, covers = topics[n - 1]
    add(n, "outline", "", "Understand", name + " guides the next decisions.", take, [],
        f"Blue outline panel with five topic cards; highlight card {n}, earlier cards full strength and "
        "future cards pale blue at 40% opacity. Place the take-home message beside the cards.",
        ["On arrival show the outline and current card.", "Reveal the take-home message."], covers,
        "This opening places the next decisions in the whole lecture and sets the criterion for success.",
        [f"We now turn to {name.lower()}.", f"Read the take-home: {take[0]}",
         "Link the prior problem to the decision we will make next."])


def lesson(topic, kind, concept, headline, text, visual, refs, rationale, talk,
           stage="Understand", data="illustration", evidence=None, labels=None, steps=None, minutes=2):
    add(topic, kind, concept, stage, headline, text, labels or [], visual,
        steps or ["On arrival show the setup and axes or objects described.",
                  "Reveal the first marked comparison or calculation.",
                  "Reveal the conclusion on the same display."],
        refs, rationale, talk, data, evidence, minutes)


add(0, "cover", "", "Understand", "Signal preprocessing protects the meaning of a measurement.", [], [],
    "A motor and its vibration trace occupy the centre; title above, no numerical claims.",
    ["On arrival show the motor and title.", "Reveal its trace beside the motor."], ["LO1", "LO2", "LO3"],
    "The motor establishes the measurement that will connect later decisions.",
    ["A sensor gives us a record, not automatic truth.", "We will inspect, repair and judge that record.",
     "The same motor example will return throughout the lecture."], minutes=1)
add(0, "roadmap", "", "Understand", "Five decisions turn a raw record into a usable one.",
    [t[0] for t in topics], [], "Blue edge-to-edge panel with five numbered, distinct-tint cards and drawings: "
    "gauge, gap, spike, baseline and scale. Cards stack vertically on a phone.",
    ["On arrival show the five cards.", "Reveal their direction from inspection to decision."],
    ["4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7"],
    "The map groups the seven subtopics into five decisions before the cases give them purpose.",
    ["We start by examining quality.", "Then we handle gaps, suspect points, baseline and scale.",
     "Applications appear within these decisions, rather than as a disconnected list."])

lesson(0, "why", "offset-case", "A 21° offset can matter to a flight system.",
       ["Lion Air 610: one contributing factor among several."],
       "Sober instrument illustration: reference arrow at 0° and sensor arrow at 21°, no crash scene.",
       ["4.1.4", "4.5.6"], "A real systematic offset makes the first quality decision consequential without implying a single cause.",
       ["Investigators identified a mis-calibrated replacement angle-of-attack sensor.",
        "It was 21 degrees out of alignment after an earlier repair; several factors contributed.",
        "A repeatable sensor value can still be wrong; how would we recognise it?"],
       data="E10", evidence=["E10"])
lesson(0, "why", "ozone-case", "A suspect value can be the discovery.", ["Antarctic ozone below 180 DU was flagged."],
       "A schematic ozone gauge shows a point below a 180 DU flag line and a separate ground reading near 300 DU.",
       ["4.4.5"], "The ozone case establishes the cost of treating every flag as an error before outlier methods appear.",
       ["NASA processing flagged low values in 1983; the data were noticed, not erased.",
        "A ground reading around 300 DU cast doubt on them; others announced the ozone hole in 1985.",
        "A flag asks for investigation, not automatic replacement."], data="E9", evidence=["E9"])
lesson(0, "why", "wearable-case", "One lost sensor can leave a wearable with a gap.",
       ["Imputation can help a health classifier."], "Wearable with one of several sensor streams interrupted; "
       "a dashed bridge feeds a classifier.", ["4.3", "4.7.3"],
       "This case makes missingness concrete while showing why reconstruction is useful but conditional.",
       ["A health classifier can lose an input when one wearable sensor is missing.",
        "Across seven tasks, a classifier-aware method achieved accuracy within 5% of a no-missing baseline.",
        "That result concerns one missing sensor and classifier performance, not exact recovery of every value."],
       data="E1", evidence=["E1"])
lesson(0, "why", "ai-objection", "Can AI clean the data for us?", ["Sometimes; validate it for the signal."],
       "Two schematic gaps: frequently changing signal above, monotonic signal below; AI box bridges each.",
       ["4.3.5", "4.7.3"], "The strongest objection is addressed before teaching hand methods as a basis for judgment.",
       ["AI can fill some gaps well, so it is a serious option.",
        "In one wearable study transformers beat baselines for frequently changing signals, but not monotonic ones.",
        "Performance depends on the signal and task; compare on held-out known data before trusting a fill."],
       data="E3", evidence=["E3"], stage="Evaluate")

outline(1)
lesson(1, "analogy", "measurement", "A biased ruler can repeat the same wrong length.", [],
       "A ruler with its zero shifted 1 cm measures the same book three times; three matching marks sit away from true length.",
       ["4.1.1", "4.1.2", "4.1.4"], "The shifted ruler maps true length to truth, readings to sensor outputs, and shifted zero to bias.",
       ["Imagine measuring a book with a shifted ruler.", "The marks agree with each other but miss the true end: precise, inaccurate.",
        "Unlike this fixed ruler, real sensors can also wander randomly or drift over time."])
lesson(1, "goal", "measurement", "We want vibration, but the sensor adds error.", ["Truth + measurement error = reading"],
       "Motor at left, clean sine in blue and error in orange join into measured trace at right; axes time 0–1 s, "
       "amplitude −2 to 2 m/s².", ["4.1.1", "4.1.4"],
       "The equation connects the ruler's truth and shifted zero to the actual sensor measurement.",
       ["The desired quantity is vibration at the motor.", "A sensor and its environment can introduce random and systematic errors.",
        "For teaching we know the truth; in a real measurement we need a reference to estimate error."], data=signal)
lesson(1, "check", "measurement", "Which error stays fixed across samples?",
       ["Offset: +0.5 m/s²"], "Plot truth and samples at 0–1 s, −2 to 2 m/s²; measured values are truth plus "
       "0.5 m/s²; show a separate conceptual random scatter around the offset curve.", ["4.1.4", "4.1.6"],
       "The same clean record makes the difference between systematic shift and varying error visible.",
       ["The orange curve sits 0.5 m/s² above the blue truth at every time.",
        "Random error changes from reading to reading; the separately sketched scatter illustrates its role.",
        "An offset does not become random just because its cause is unknown."], data=signal + " Offset +0.5 m/s²; scatter schematic only.")
lesson(1, "check", "accuracy", "Which sensor is precise but inaccurate?", ["A: 10, 10, 10; B: 9, 10, 11", "Reference: 10"],
       "Two small dot rows on common scale 8–12, with reference line at 10; then move A's three dots to 12.",
       ["4.1.2"], "A prediction checks the ruler distinction before the quantitative noise measure.",
       ["After A moves, compare each cluster with the reference.", "A at 12, 12, 12 is precise but inaccurate; "
        "B averages 10 but varies.", "Accuracy means closeness to truth; precision means closeness among repeated readings."],
       stage="Evaluate", data="Synthetic teaching readings; same units throughout.")
lesson(1, "method", "snr", "SNR compares signal power with noise power.",
       ["SNR = 10 log₁₀(Psignal / Pnoise)", "100 / 1 → 20 dB"],
       "Two power bars of 100 and 1 in matching units; a calculation arrow leads to 20 dB.", ["4.1.5"],
       "A worked power ratio turns a qualitative noise claim into a comparable quantity.",
       ["SNR is the ratio of signal power to noise power, expressed in decibels.",
        "Here 10 log₁₀(100/1) = 20 dB; the ratio must use like power units.",
        "Higher SNR generally means noise is smaller relative to the wanted signal; bias is a separate issue."],
       data="Synthetic teaching power values: 100 and 1 in the same power units.")
lesson(1, "signal", "measurement", "A raw record can fail in several ways.",
       ["Gap · duplicate · invalid · spike"], "One 0–1 s motor trace with a gap at 0.2 s, repeated timestamp at "
       "0.3 s, invalid value marker at 0.4 s and spike at 0.7 s; ordinate −2 to 3 m/s².",
       ["4.2.1", "4.2.2", "4.2.3", "4.2.4", "4.1.6"],
       "A visual inspection introduces distinct faults that require different responses.",
       ["Inspect timestamps and values before calculating summary numbers.", "A duplicate timestamp and an invalid reading are not the same as a missing value.",
       "A spike is only suspect until we check its cause."], data=signal + " Damage is schematic at named times.",
       stage="Explore")
lesson(1, "limits", "quality-issues", "Clipping destroys information above the limit.", ["Clipped peaks cannot be recovered exactly."],
       "Same motor truth and observed trace with ±0.6 m/s² horizontal clipping limits; axes 0–1 s, −1.2 to 1.2 m/s².",
       ["4.2.6", "4.1.3"], "The flat peaks show an irreversible fault before students assume every defect is repairable.",
       ["A saturated sensor reports its limit even when the input rises further.",
        "Many true peaks produce the same clipped plateau, so the original peak is not uniquely recoverable.",
        "Change the range or reacquire data if possible; mark the affected segment unreliable."], data=signal + " Hard clip to ±0.6 m/s².", stage="Evaluate")
lesson(1, "check", "timing", "Do these samples arrive regularly?", ["Times: 0.0, 0.1, 0.3 s"],
       "Three time marks along a 0–0.3 s axis; show intervals 0.1 and 0.2 s.", ["4.2.7", "4.1.3"],
       "The timing check prevents a clean-looking amplitude plot from hiding irregular sampling.",
       ["Compare successive timestamp differences, not just the values.", "The intervals are 0.1 and 0.2 s, so sampling is irregular.",
        "Inspect the acquisition record before assuming whether a sample is missing or timing has shifted."],
       data="Synthetic teaching timestamps in seconds.", stage="Evaluate")

outline(2)
lesson(2, "analogy", "gap", "A missing stepping stone forces a choice of path.", [],
       "Three stones across a stream; middle stone absent, then dashed bridge between the two intact stones.",
       ["4.3.1", "4.3.5"], "Stones map to observed samples, the gap to a missing sample and the dashed bridge to an estimate.",
       ["A missing stone is not itself an observation.", "We can bridge it using what is on either side, but the bridge is our construction.",
        "Unlike physical stones, a signal may have changed sharply within a gap without leaving a visible trace."])
lesson(2, "signal", "gap", "A missing sample leaves a hole in the motor record.", [],
       "Plot the common clean motor signal at 0–1 s, −1.2 to 1.2 m/s²; hide sample at 0.2 s as an open circle.",
       ["4.3.1"], "The stepping-stone gap becomes a timestamped signal gap with the teaching truth available for comparison.",
       ["At 0.2 s the recorded value is missing, even though the motor continued to move.",
        "The open circle marks a missing observation, not a zero.", "Next we will estimate it from its neighbours."],
       data=signal + " Sample at 0.2 s withheld; truth is sin(0.4π) ≈ 0.951 m/s².")
lesson(2, "method", "gap", "Linear interpolation joins the neighbouring values.",
       ["At 0.2 s: (0.588 + 0.951) / 2 = 0.770 m/s²"],
       "Zoom to times 0.1–0.3 s and values 0.5–1.0 m/s²; connect 0.588 and 0.951 with a straight segment.",
       ["4.3.3"], "The midpoint calculation makes interpolation reproducible without programming.",
       ["The known neighbours at 0.1 and 0.3 s are approximately 0.588 and 0.951 m/s².",
        "The missing time is halfway between them, so their average is approximately 0.770 m/s².",
        "The withheld truth is approximately 0.951, so this plausible estimate still has error."], data=signal + " Withheld 0.2 s; values rounded to three decimals.")
lesson(2, "before_after", "gap", "A filled gap is still an estimate.", ["Estimate 0.770; truth 0.951 m/s²"],
       "Overlay original gap, straight-line fill and known truth on identical 0–1 s, −1.2 to 1.2 m/s² axes; "
       "mark the filled point and its vertical difference.", ["4.3.3", "4.3.5"],
       "The shared axes reveal the curvature lost by interpolation rather than celebrating a complete-looking line.",
       ["The filled record is continuous, but the known teaching truth sits above the estimate.",
        "The difference is about 0.181 m/s²; a longer or more dynamic gap may be worse.",
        "Retain a missingness flag and the original record for later analysis."], data=signal + " Missing at 0.2 s; linear estimate 0.7695 m/s².", stage="Evaluate")
lesson(2, "limits", "fill-choices", "Different fills make different assumptions.",
       ["Neighbours: 2, gap, 6", "Forward 2 · backward 6 · linear 4"],
       "Three vertically stacked mini timelines, each 0–2 s and 0–6 units, reveal a different filled midpoint.",
       ["4.3.2", "4.3.3", "4.3.4"], "Comparing fills makes their assumptions explicit before students select one.",
       ["Forward fill carries the earlier value 2; backward fill uses the later value 6.",
        "Linear interpolation gives 4 halfway between them; all three are guesses.",
        "A mean or median replacement uses a chosen reference set and may flatten local changes."],
       data="Synthetic teaching example: observations 2 and 6 at equally spaced times.")
lesson(2, "check", "fill-choices", "Should a long gap be filled with a straight line?",
       ["What could be missed?"], "A long dashed bridge spans two samples; reveal a hidden peak as one possible truth.",
       ["4.3.5", "4.7.3"], "This check asks students to defend uncertainty before moving to anomaly detection.",
       ["A straight line may be useful as an estimate, but it cannot establish what happened in the gap.",
        "A peak, change of state or drift could be missed; flag the gap and validate any method on known data.",
        "The wearable example showed useful downstream classification, not guaranteed waveform recovery."], stage="Evaluate")

outline(3)
lesson(3, "analogy", "outlier", "An unusual parcel deserves inspection, not disposal.", [],
       "A sorting belt carries similar parcels and one large parcel into an inspection bay; it remains intact.",
       ["4.4.5"], "Parcels map to samples, unusual size to a flagged value and the inspection bay to independent investigation.",
       ["A large parcel might be damaged or a legitimate special delivery.",
        "A flag separates it for checking; it does not establish which explanation is true.",
        "Unlike parcel size, a signal's normal range can vary with time and operating condition."])
lesson(3, "signal", "outlier", "A spike can be an error or a real event.", [],
       "Common motor trace, 0–1 s, −1.2 to 3.2 m/s²; at 0.5 s show a suspect value 3 m/s² "
       "and the hidden clean truth 0 m/s².", ["4.2.4", "4.4.5"],
       "The parcel distinction becomes a concrete flag on the recurring signal.",
       ["The 3 m/s² point is unusual relative to its neighbours.", "A loose connection and a real impact are both possible causes.",
        "Here we know it was injected; in practice use another sensor or event log before replacing it."],
       data=signal + " Replace sample at 0.5 s with 3 m/s² for a known injected spike.")
lesson(3, "method", "threshold", "A threshold flags values outside a chosen range.",
       ["Flag if |x| > 2 m/s²", "3 m/s² → flag"], "Show the motor sample at 3 and horizontal thresholds at ±2 "
       "on axes 0–1 s and −2.5 to 3.5 m/s².", ["4.4.1"],
       "A simple rule makes a flag operational while keeping the judgment separate from the decision.",
       ["For this teaching example the assumed plausible limit is ±2 m/s².", "The 3 m/s² point exceeds it and is flagged.",
        "Real limits must follow sensor range and operating context; a genuine impact can exceed a threshold."],
       data=signal + " Teaching threshold ±2 m/s²; injected sample 3 m/s².")
lesson(3, "method", "z-outlier", "An outlier can inflate its own z-score denominator.",
       ["0, 0, 0, 10: mean 2.5; SD 4.33", "z(10) = 1.73"],
       "Four dots on 0–10 scale, then reveal mean and population standard deviation as a calculation.", ["4.4.2"],
       "The small calculation exposes masking before z-score is used as a detection rule.",
       ["Using population SD, the mean is 2.5 and the SD is √18.75 ≈ 4.33.",
        "The largest point has z = (10−2.5)/4.33 ≈ 1.73, below a common absolute cutoff of 3.",
        "The outlier itself raises both mean and spread; a fixed z cutoff can miss it."],
       data="Synthetic values 0, 0, 0, 10; population standard deviation.")
lesson(3, "method", "iqr", "IQR flags points far beyond the middle half.",
       ["Q1 = 1; Q3 = 3; IQR = 2", "Upper fence = 6"],
       "Six ordered points 1, 1, 2, 3, 3, 10 on a 0–10 scale; mark quartiles and upper fence at 6.", ["4.4.3"],
       "A resistant spread provides a contrast with the outlier-inflated standard deviation.",
       ["Using the median-of-halves convention, Q1 is 1 and Q3 is 3 for these six values.",
        "IQR is 2; the upper 1.5-IQR fence is 3 + 1.5×2 = 6, so 10 is flagged.",
        "Quartile conventions differ for small samples; a flag still needs investigation."], data="Synthetic values 1, 1, 2, 3, 3, 10; halves are 1, 1, 2 and 3, 3, 10.")
lesson(3, "method", "hampel", "Hampel compares a point with its local median.",
       ["Window: 0, 1, 10, 1, 2", "Median 1; MAD 1; limit 4.448"],
       "Five-point window on a number line; show absolute deviations 1, 0, 9, 0, 1 and the upper bound 5.448.",
       ["4.4.4"], "Local robust comparison prepares a targeted repair without introducing general smoothing.",
       ["The window median is 1; absolute deviations are 1, 0, 9, 0, 1, so MAD is 1.",
        "With k=3 the distance limit is 3 × 1.4826 × MAD = 4.4478; 10 is farther than that from 1.",
        "The upper bound is 5.4478; the constant makes MAD comparable to standard deviation for normal data."],
       data="Synthetic window 0, 1, 10, 1, 2; k=3; MAD is median absolute deviation.")
lesson(3, "before_after", "outlier", "Repair only a confirmed bad point.", ["Flagged 10 → local median 1"],
       "Values 0, 1, 10, 1, 2 before and after on identical index 1–5 and value 0–10 axes; retain a ghost at 10.",
       ["4.4.4", "4.4.5"], "The ghost preserves what replacement removes and distinguishes outlier repair from smoothing.",
       ["If an independent check confirms the centre point is faulty, replace only that point with local median 1.",
        "The original 10 and its flag remain in the audit trail; replacing a genuine event would erase evidence.",
        "Hampel here is targeted outlier repair, not the smoothing and filter design reserved for Part 7."],
       data="Synthetic window 0, 1, 10, 1, 2; replace only the confirmed faulty value.", stage="Apply")
lesson(3, "limits", "outlier", "Removing too much can distort the record.",
       ["Flag, investigate, retain the original."], "A very poor photovoltaic record loses many points under aggressive cleaning; "
       "show a sparse remainder beside the original, without implying measured counts.", ["4.4.5", "4.7.4"],
       "The photovoltaic warning broadens the ozone example into a practical limitation on cleaning.",
       ["IEA PVPS warns that when raw data quality is very low, cleaning can remove so much that the remainder "
        "no longer represents the original information.", "A clean-looking remainder may be biased.",
        "Report what was removed and whether the remaining record still represents operating conditions."],
       data="E7; schematic illustration, not measured points.", evidence=["E7"], stage="Evaluate")
lesson(3, "check", "outlier", "A spike coincides with a logged impact. Replace it?",
       ["Choose and justify."], "Motor trace with the suspect spike and a time-aligned maintenance log showing an impact.",
       ["4.4.5", "LO2"], "The decision check returns to the distinction between abnormal behaviour and measurement error.",
       ["A coincident impact supports the spike being a real event, though it is not conclusive alone.",
        "Keep and flag it while checking sensor range and independent evidence.",
        "Do not replace a point solely because it is statistically unusual."], stage="Evaluate")

outline(4)
lesson(4, "analogy", "baseline", "A scale that starts above zero shifts every reading.", [],
       "Empty weighing scale reads 0.5 kg; an object is placed on it, then its zero is reset.",
       ["4.5.1", "4.5.6"], "Empty scale offset maps to sensor baseline, object weight to desired signal, and reset to offset correction.",
       ["The empty scale should read zero but instead reads 0.5 kg.", "Every object reading inherits that offset.",
        "A motor's true mean need not be zero, so removing its mean is not always equivalent to resetting a scale."])
lesson(4, "signal", "baseline", "A constant offset raises the entire motor record.", ["Observed = truth + 0.5 m/s²"],
       "Common motor trace and offset trace on axes 0–1 s and −1.5 to 1.5 m/s², with vertical offset arrow at 0 s.",
       ["4.5.1", "4.5.6"], "The scale analogy becomes a known additive baseline on the same signal used earlier.",
       ["The orange measured trace is 0.5 m/s² above truth at every sample.",
        "A calibrated zero reference could identify that offset in practice.",
        "Without a reference, the actual baseline and a genuine constant component can be hard to separate."],
       data=signal + " Add known constant offset +0.5 m/s².")
lesson(4, "method", "baseline", "Subtract a known offset from each reading.", ["1.088 − 0.500 = 0.588 m/s²"],
       "At 0.1 s show observed point 1.088 and a 0.5 downward arrow to corrected 0.588 m/s².",
       ["4.5.3", "4.5.6"], "One sample calculation makes baseline subtraction concrete and auditable.",
       ["At 0.1 s the truth is about 0.588 and the offset reading about 1.088 m/s².",
        "Subtract the known 0.500 m/s² offset to obtain approximately 0.588 m/s².",
        "The correction is justified here because the injected offset is known, not inferred from the waveform alone."],
       data=signal + " Known offset +0.5 m/s²; rounded sample values.")
lesson(4, "before_after", "baseline", "A justified subtraction restores this teaching signal.", [],
       "Overlay original offset and corrected points with clean truth on same 0–1 s, −1.5 to 1.5 m/s² axes; "
       "corrected and truth coincide, original remains dashed.", ["4.5.3"],
       "The same axes show both the improvement and the original baseline that was removed.",
       ["The corrected record coincides with the clean teaching truth because the offset was known exactly.",
        "Retain the uncorrected record and correction value for traceability.",
        "A wrong calibration would leave an error, as the next case shows."], data=signal + " Add then subtract exactly 0.5 m/s².", stage="Apply")
lesson(4, "limits", "baseline", "A correction can leave a systematic error.",
       ["Chicago-area PM₂.₅: roughly 30% low"], "Reference and corrected air-sensor bars in a local study; "
       "schematic 100 and 70 units illustrate the approximate ratio, not measured concentrations.",
       ["4.1.3", "4.7.1"], "The real air-sensor study prevents the ideal known-offset example from implying universal success.",
       ["A Chicago-area study found corrected PurpleAir data underestimated PM₂.₅ by roughly 30% in a best-fit model.",
        "This is a result for that region and study, not a universal correction factor.",
        "Compare corrected values with an independent reference and report residual error."],
       data="E2; schematic 100:70 ratio, not measured concentrations.", evidence=["E2"], stage="Evaluate")
lesson(4, "method", "detrend", "A changing baseline needs a different model.",
       ["Observed = signal + 0.2t", "Subtract 0.2t when justified"],
       "Plot motor truth and linearly drifting observed trace, plus baseline line, time 0–1 s and amplitude −1.2 to 1.2 m/s².",
       ["4.2.5", "4.5.2", "4.5.5"], "A slope distinguishes drift from the constant offset just corrected.",
       ["The teaching drift grows linearly by 0.2 m/s² each second.", "At 1 s the drift is 0.2 m/s²; subtracting "
        "the known drift model removes it here.", "Nonlinear drift needs a suitable validated model; an over-flexible trend can remove real changes."],
       data=signal + " Add known drift 0.2t m/s², t in seconds.")
lesson(4, "apply", "drift-case", "Chemical sensors can drift over years.",
       ["Compensation must be tested across conditions."], "An electronic nose and three calendar markers; a schematic "
       "baseline shifts with age, followed by a compensation block.", ["4.5.2", "4.7.4"],
       "A real application connects the simplified drift model to an intelligent monitoring system.",
       ["In a chemical-sensor dataset collected over three years, drift degraded recognition.",
        "A neural compensation method had the lowest average error among compared models, but was second best on one test set.",
        "Validate across time and conditions; a single average does not ensure the best result everywhere."],
       data="E8; schematic curve.", evidence=["E8"], stage="Apply")
lesson(4, "check", "mean-removal", "Does subtracting the mean always remove error?",
       ["Values: 2, 4, 6; mean 4", "After subtraction: −2, 0, 2"],
       "Three points on a −2 to 6 scale move down by 4 units; show the original mean line.",
       ["4.5.4", "4.5.5"], "The calculation tests whether a removed constant was actually known to be unwanted.",
       ["The mean is (2+4+6)/3 = 4; subtracting it gives −2, 0, 2.",
        "This centers the data but also removes any genuine constant component.",
        "Use a reference or task requirement before calling the mean an error."], data="Synthetic values 2, 4, 6 in a common unit.", stage="Evaluate")

outline(5)
lesson(5, "analogy", "scaling", "Two rulers can express the same length differently.", [],
       "One object aligned with a 100 cm ruler and a 1 m ruler; endpoints coincide.", ["4.6.3", "4.6.4"],
       "Object length maps to the physical signal and ruler markings to numerical units and scale.",
       ["The object is unchanged when we express 100 cm as 1 m.",
        "Scaling changes numerical representation; it does not repair the physical measurement.",
        "Unlike a simple unit conversion, min-max scaling depends on a selected data range."])
lesson(5, "signal", "scaling", "Scaling changes the numbers on the motor record.",
       ["1 m/s² = 100 cm/s²"], "The common motor curve on two aligned panels, time 0–1 s, left −1 to 1 m/s² "
       "and right −100 to 100 cm/s²; identical shape.", ["4.6.3", "4.6.4"],
       "The common record shows a unit conversion without changing the underlying physical motion.",
       ["Multiply every m/s² value by 100 to express it in cm/s².",
        "A peak of 1 m/s² becomes 100 cm/s², while the physical vibration is the same.",
        "Record the units so that a later analyst does not confuse amplitude changes with conversion."], data=signal)
lesson(5, "method", "minmax", "Min-max scaling maps a chosen range to zero through one.",
       ["(x − min) / (max − min)", "x = 2, min = 0, max = 4 → 0.5"],
       "A number line 0–4 maps endpoints to 0 and 1 and the middle value 2 to 0.5.", ["4.6.1"],
       "The hand calculation distinguishes data-dependent normalisation from unit conversion.",
       ["Subtract the chosen minimum and divide by the range.", "For 2 in the range 0 to 4, (2−0)/(4−0) = 0.5.",
        "The method is undefined for zero range; new values outside the original range may lie outside 0 to 1."],
       data="Synthetic x=2, selected minimum 0, maximum 4.")
lesson(5, "method", "standardise", "Standardisation expresses distance in standard deviations.",
       ["z = (x − mean) / SD", "x = 6, mean = 4, SD = 2 → z = 1"],
       "Number line with mean 4 and value 6 one standard deviation to its right; second axis marks z=0 and z=1.",
       ["4.6.2"], "This use of z-score transforms every value, while the earlier use flagged an unusually large one.",
       ["Subtract the mean and divide by the standard deviation.", "Here (6−4)/2 = 1, so the value is one standard deviation above the mean.",
        "This is undefined when SD is zero; outliers can affect the mean and SD used to scale all values."],
       data="Synthetic x=6, mean=4, SD=2 in the same units.")
lesson(5, "limits", "scaling", "Choose a scale that preserves the decision.",
       ["Keep units and fitted scale parameters."], "Two identical physical motor traces shown with separate min-max "
       "scales; a taller original trace becomes the same height as a smaller one.", ["4.6.5", "4.7.4"],
       "The comparison shows how per-record normalisation can conceal absolute amplitude differences.",
       ["If absolute vibration matters, independently scaling each record can hide differences in severity.",
        "For a model, fit scaling on training data and apply the same parameters to later data.",
        "Keep the original units, parameters and unscaled values alongside the transformed record."], stage="Evaluate")
lesson(5, "innovate", "iot", "A monitoring system can keep both data and uncertainty.",
       ["Sensor → checks → flags → decision"], "A left-to-right IoT chain: sensor, timestamp and range checks, "
       "flagged record, human or model decision; an archive branches from the sensor.",
       ["4.7.1", "4.7.2", "4.7.4"], "The chain integrates detection, provenance and a decision for automated monitoring.",
       ["An environmental or robotic sensor sends values and timestamps to quality checks.",
        "A flag and the original reading travel with any corrected value; a model can use this uncertainty.",
        "Validate against references and escalate ambiguous events instead of silently overwriting them."], stage="Innovate")
lesson(5, "activity", "activity", "Investigate the records before choosing repairs.",
       ["Find faults; justify each repair.", "Keep original and corrected vibration for Part 5."],
       "Two labelled worksheets: temperature readings with missing, unrealistic, offset and drift entries; "
       "a motor segment with original and corrected traces on matching axes. Leave space for group annotations.",
       ["ACT", "LO1", "LO2", "LO3"], "The activity asks groups to combine fault identification, justified correction "
       "and comparison, while preserving material needed in Part 5.",
       ["In groups inspect a supplied temperature dataset for missing values, unrealistic readings, offset and drift.",
        "Propose a method for each and explain what evidence would distinguish error from a genuine change.",
        "Compare the original and corrected motor-vibration segment on the same scale and retain both for Part 5.",
        "Discuss what the correction may have lost and what cannot be recovered; no programming is required."],
       data="Instructor-supplied temperature dataset and motor segment; no dataset values invented here.",
       stage="Apply", minutes=10)
lesson(5, "check", "assessment", "Which repair would you trust, and why?",
       ["Gap, spike, drift: choose one."], "Three small labelled symbols: gap, spike and sloping baseline; "
       "reveal a decision path under each.", ["LO1", "LO2", "LO3"],
       "The assessment checks transfer from the group exercise to an individual decision.",
       ["Choose one defect and name the evidence you need before changing it.",
        "A short gap may be interpolated with a flag; a spike needs investigation; drift needs a justified reference or model.",
        "Each answer should state what may be lost and retain the original."], stage="Evaluate", minutes=2)
add(0, "recap", "", "Evaluate", "Good preprocessing preserves evidence and states uncertainty.",
    ["Inspect → choose → compare → document"], [], "Four connected cards in sequence with a motor trace beneath.",
    ["On arrival show inspection.", "Reveal choice and comparison.", "Reveal documentation and retained original."],
    ["LO1", "LO2", "LO3"], "The recap consolidates the complete decision process after assessment.",
    ["Start with values and timestamps, not an automatic correction.",
     "Select a method using the fault and task, then compare with evidence where possible.",
     "Document flags, lost information and the original record for the next analysis."])
add(0, "close", "", "Innovate", "A trustworthy decision starts with a traceable signal.", [], [],
    "Motor, preserved raw trace and corrected trace feed a decision icon; original remains visible.",
    ["On arrival show the motor and original trace.", "Reveal the corrected trace and decision, linked to the original."],
    ["LO3", "ACT"], "The closing takeaway connects the retained motor segment to the next part's analysis.",
    ["A complete-looking record is not necessarily a faithful one.",
     "Carry the original, corrected segment and quality flags into Part 5.",
     "Ask what the next analysis can and cannot infer from those choices."], minutes=1)

result = {
    "part": "part4_signal_preprocessing", "title": "Signal Preprocessing and Data Quality",
    "relevance": {
        "verdict": "Relevant",
        "why": "Measurement errors and gaps can affect decisions; checked cases show offsets and useful imputation.",
        "against": "Correction can leave bias, erase genuine events or remove too much; AI can fill some gaps well, "
                   "but performance depends on signal and task (E2, E3, E7, E9).",
    },
    "topics": [{"n": i + 1, "name": name, "take_home": take, "covers": covers}
               for i, (name, take, covers) in enumerate(topics)],
    "slides": slides,
    "plan_changes": [],
}
path = Path("slides/part4_signal_preprocessing/storyboard/draft.json")
path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{len(slides)} slides, {sum(s['minutes'] for s in slides)} minutes")
