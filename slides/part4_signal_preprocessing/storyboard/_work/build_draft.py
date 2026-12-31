"""Rebuild the Part 4 storyboard and verify the simulated examples."""
from pathlib import Path
import json

import numpy as np

root = Path(__file__).resolve().parents[1]
t = np.arange(101) / 500
ideal = np.sin(2 * np.pi * 25 * t)
noise = np.random.default_rng(42).normal(0, 0.05, t.size)
a = ideal + noise
hours = np.arange(144) / 6
b = 24 - 3 * np.cos(2 * np.pi * hours / 24)
b += np.random.default_rng(7).normal(0, 0.1, hours.size)

window = a[8:17].copy()
window[4] = 3
q1, median, q3 = np.quantile(window, [0.25, 0.5, 0.75])
mad = np.median(abs(window - median))
gap = np.linspace(a[4], a[7], 4)
snr = 10 * np.log10(np.mean(ideal[:100] ** 2) / np.mean(noise[:100] ** 2))
estimate = (a[11] + a[13]) / 2
checks = [
    (snr, 25.23, 2),
    (a[5], 0.935, 3),
    (a[15], -1.043, 3),
    (a[5] * 100, 93.49, 2),
    (a[15] * 100, -104.30, 2),
    (a[10] + 0.5, 0.544, 3),
    (a.min(), -1.072, 3),
    (a.max(), 1.040, 3),
    (-a.min() / np.ptp(a), 0.508, 3),
    (gap[1], 0.833, 3),
    (gap[2], 0.813, 3),
    (a[6] - gap[2], 0.144, 3),
    (b[48], 25.44, 2),
    (b[96], 25.37, 2),
    ((b[48] + b[96]) / 2, 25.40, 2),
    (b[72], 26.95, 2),
    (b[120], 22.51, 2),
    (window.mean(), -0.003, 3),
    (window.std(), 1.196, 3),
    ((3 - window.mean()) / window.std(), 2.51, 2),
    (q3 - q1, 1.194, 3),
    (q3 + 1.5 * (q3 - q1), 2.057, 3),
    (mad, 0.658, 3),
    (3 * 1.4826 * mad, 2.925, 3),
    (3 - median, 3.270, 3),
    (median - a[12], 0.314, 3),
    (estimate, -0.511, 3),
    (estimate - a[12], 0.073, 3),
]
for value, expected, places in checks:
    assert round(float(value), places) == expected, (value, expected)

print("Motor window", window.round(3))
print("Room checks", b[[0, 96, 120]].round(2))
print("Logger checks", (b + 1 + 0.1 * hours)[[0, 96, 120]].round(2))
print("Verified", len(checks), "values")

topic_0 = [
    {
        "id": "preprocessing",
        "topic": 0,
        "kind": "cover",
        "concept": "",
        "stage": "Understand",
        "format": "I",
        "minutes": 0.5,
        "headline": "Signal Preprocessing and Data Quality",
        "text": [],
        "labels": ["Motor housing"],
        "visual": "A blue accelerometer bolted to a motor fills the centre, with a cable leading to a recorder.",
        "animation": ["Start with the motor and the title.","Light the recorder display as the shaft turns."],
        "data": "illustration",
        "rationale": "The motor gives students a physical source for the numbers they will inspect.",
        "talk": [
            "Imagine you are responsible for this motor.",
            "A technician sends you a record of its motion.",
            "What must you check before you act on it?",
        ],
        "plan_refs": ["LO1","LO2","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "route",
        "topic": 0,
        "kind": "roadmap",
        "concept": "",
        "stage": "Understand",
        "format": "G",
        "minutes": 1,
        "headline": "Our route through the record",
        "text": [
            "Assess signal quality",
            "Find and fill gaps",
            "Investigate outliers",
            "Correct the baseline",
            "Scale and decide",
        ],
        "labels": [],
        "visual": (
            "Blue panel at left. Five tinted numbered cards show a target, a broken line, a peak, a "
            "tilted ruler and a dial."
        ),
        "animation": [
            "Show the target and broken line first.",
            "Bring in the peak beside the gap to distinguish extra values from missing ones.",
            "Reveal the ruler and dial to finish the route.",
        ],
        "data": "illustration",
        "rationale": "The order puts inspection before any operation that could hide a fault.",
        "talk": [
            "We will use a motor and a room thermometer.",
            "First decide what you can trust.",
            "At the end you will defend a repair and its effect on a decision.",
        ],
        "plan_refs": ["4.1","4.2","4.3","4.4","4.5","4.6","4.7"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "angle-offset",
        "topic": 0,
        "kind": "why",
        "concept": "",
        "stage": "Understand",
        "format": "I",
        "minutes": 1.5,
        "headline": "A sensor reported an angle 21° out of alignment.",
        "text": ["Lion Air flight 610","One of several contributing factors"],
        "labels": ["Reference","Sensor"],
        "visual": (
            "A sober side view of an angle sensor with a grey reference ray and an amber ray sharing "
            "a pivot. No flight scene."
        ),
        "animation": [
            "Show the grey reference ray alone on the instrument face with the pivot at its centre.",
            "Turn the amber pointer from the reference through 21° and hold the arc.",
            "Rotate both rays together through 10° to illustrate a constant separation.",
        ],
        "data": "E10. Pointer motion is illustrative.",
        "rationale": (
            "The fixed separation shows how a moving instrument can carry a persistent error into a "
            "flight system."
        ),
        "talk": [
            "What if a sensor follows every change faithfully?",
            "Investigators found a replacement angle-of-attack sensor had been miscalibrated during "
            "repair.",
            "The 21° misalignment was one of several factors in the accident.",
            "Now consider a reading that looks wrong because nature changed.",
        ],
        "plan_refs": ["4.1.4","4.5.6"],
        "evidence": ["E10"],
        "controls": "",
    },
    {
        "id": "ozone-flag",
        "topic": 0,
        "kind": "why",
        "concept": "",
        "stage": "Understand",
        "format": "H",
        "minutes": 2,
        "headline": "A suspect reading pointed to the Antarctic ozone hole.",
        "text": ["October 1983","NASA flagged values below 180 DU."],
        "labels": ["Satellite","Ground station"],
        "visual": (
            "A vertical ozone gauge from 0 to 350 Dobson units with a dashed line at 180 and separate "
            "satellite and ground markers."
        ),
        "animation": [
            "Start with the dashed 180 DU threshold across the gauge.",
            "Shade the region below it and pin a flag inside the band without choosing a value.",
            "Place the ground marker near 300 DU and bracket the disagreement.",
        ],
        "data": "E9. Gauge shows a range rather than a specific retrieval.",
        "rationale": (
            "The conflict between instruments gives students a reason to investigate a flag before "
            "changing a value."
        ),
        "talk": [
            "Would you trust a satellite reading below the expected range?",
            "NASA staff noticed these readings. A ground station reporting about 300 Dobson units "
            "cast doubt on them.",
            "That reference delayed the conclusion. Other researchers announced the hole in 1985.",
            "What happens when a reading is missing altogether?",
        ],
        "plan_refs": ["4.4.5"],
        "evidence": ["E9"],
        "controls": "",
    },
    {
        "id": "wearable-loss",
        "topic": 0,
        "kind": "why",
        "concept": "",
        "stage": "Understand",
        "format": "S",
        "minutes": 2,
        "headline": "A wearable classifier can cope with one missing sensor.",
        "text": ["Seven health tasks","Accuracy within 5% of the complete baseline"],
        "labels": ["Inputs","Estimate","Decision"],
        "visual": (
            "A wrist device feeds a classifier box through three illustrative wires. A dashed bypass "
            "runs above the middle wire."
        ),
        "animation": [
            "Show three solid blue paths from the wrist device to the classifier on the right. Move a "
            "dot down each wire.",
            "Break the middle path and stop its moving dot at the break.",
            "Send a hollow estimate along the bypass into the classifier.",
            "Reveal the study result beside the output box.",
        ],
        "data": "E1. Wiring illustrates one missing stream.",
        "rationale": "A downstream accuracy measure gives a practical reason to estimate missing inputs.",
        "talk": [
            "Imagine a health application losing one stream.",
            "The researchers estimated missing inputs with the classifier in mind.",
            "The result concerns classification across seven tasks with one sensor missing. "
            "Individual estimates could still be wrong.",
            "Could a general AI model do this for every signal?",
        ],
        "plan_refs": ["4.3","4.7.3"],
        "evidence": ["E1"],
        "controls": "",
    },
    {
        "id": "ai-objection",
        "topic": 0,
        "kind": "why",
        "concept": "",
        "stage": "Evaluate",
        "format": "V",
        "minutes": 3,
        "headline": "Can AI clean the data for us?",
        "text": ["Transformers beat the baselines for frequently changing signals."],
        "labels": ["Frequent changes","One direction"],
        "visual": (
            "Two wearable study cards show schematic arrows alternating up and down on the left and "
            "three upward arrows on the right."
        ),
        "animation": [
            "Show the alternating arrows on the left and rising arrows on the right, leaving the "
            "middle slot blank on both cards.",
            "Insert a hollow arrow in each slot to represent an estimate.",
            "Mark the left card with a winning ribbon and leave the right card without one.",
            "Reveal the result across the two cards.",
        ],
        "data": "E3. Arrow patterns illustrate signal types.",
        "rationale": "The objection becomes a testable choice between methods for a particular kind of signal.",
        "talk": [
            "AI can help. Which signal would you test first?",
            "The study compared ten physiological and behavioural signals.",
            "Transformers outperformed the baselines for frequent changes. They lacked that advantage "
            "on monotonic signals.",
            "Ask how well a simple method works on your own gaps before choosing a model.",
        ],
        "plan_refs": ["4.3.5","4.7.3"],
        "evidence": ["E3"],
        "controls": "",
    },
]

topic_1 = [
    {
        "id": "quality",
        "topic": 1,
        "kind": "outline",
        "concept": "",
        "stage": "Understand",
        "format": "G",
        "minutes": 1,
        "headline": "Assess signal quality",
        "text": ["Compare repeated readings with a reference. Look for damage before choosing a repair."],
        "labels": [],
        "visual": "Blue panel with target card in focus and four pale future cards at 40%.",
        "animation": [
            "Show all five cards with the target in full colour.",
            "Uncover the reference mark in the target drawing.",
        ],
        "data": "illustration",
        "rationale": "The reference separates repeatability from agreement with the physical quantity.",
        "talk": [
            "Start with the question of trust.",
            "We need a reference and repeated observations.",
            "Try a familiar test first.",
        ],
        "plan_refs": ["4.1","4.2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "target",
        "topic": 1,
        "kind": "analogy",
        "concept": "accuracy",
        "stage": "Understand",
        "format": "M",
        "minutes": 1.5,
        "headline": "A tight group can miss the target.",
        "text": ["Example"],
        "labels": ["Centre","Widely spread","Tightly grouped"],
        "visual": (
            "Two dartboards with blue centres. Left hits at horizontal offsets −2, 0, 2 rings. Right "
            "hits at 2, 2.1, 1.9 rings in amber."
        ),
        "animation": [
            "Start with two empty boards and a shared horizontal line crossing both blue centres.",
            "Land the three blue darts one at a time across the left centre.",
            "Land the amber darts close together to the right of the second centre.",
            "Circle each cluster and draw its mean back to the target.",
        ],
        "data": "synthetic: illustrative dart positions",
        "rationale": (
            "The centre maps to the reference, each dart to a reading, spread to precision and "
            "displacement to bias."
        ),
        "talk": [
            "Which player repeats the same aim?",
            "The tight group is more precise. Its centre is further from the target.",
            "Darts show a visible target. In a machine we often need another instrument to establish "
            "it.",
            "Watch the same distinction on a bench.",
        ],
        "plan_refs": ["4.1.1","4.1.2","4.1.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "bench",
        "topic": 1,
        "kind": "goal",
        "concept": "accuracy",
        "stage": "Understand",
        "format": "I",
        "minutes": 1,
        "headline": "We want the actual acceleration of the motor housing.",
        "text": ["The sensor also picks up measurement error."],
        "labels": ["Housing","Accelerometer","Recorder"],
        "visual": (
            "A cutaway motor with a blue motion arrow on its housing, an amber sensor and a recorder "
            "at right."
        ),
        "animation": [
            "Start with the motor stationary and the recorder blank.",
            "Move the housing and bolted sensor together along the blue arrow.",
            "Send an amber reading down the cable and show a small extra displacement on the recorder "
            "scale.",
        ],
        "data": "illustration",
        "rationale": (
            "The cutaway connects the target to housing motion and locates possible errors in the "
            "measuring chain."
        ),
        "talk": [
            "What should the recorder report?",
            "A loose mount can change the motion reaching the sensor. Electronics can add noise or "
            "bias.",
            "A repeatable display alone gives weak evidence of accuracy.",
            "Let us hold the input fixed.",
        ],
        "plan_refs": ["4.1.1","4.1.3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "repeat-trials",
        "topic": 1,
        "kind": "signal",
        "concept": "accuracy",
        "stage": "Explore",
        "format": "H",
        "minutes": 2,
        "headline": "Repeated readings reveal spread and a steady offset.",
        "text": ["Example"],
        "labels": ["Reference 10 m/s²","Sensor A","Sensor B"],
        "visual": (
            "Two horizontal dot plots from 8 to 13 m/s² with blue target ticks at 10. Stack "
            "coincident dots vertically."
        ),
        "animation": [
            "Show only the target ticks at 10 on the two horizontal scales. Keep both groups of "
            "readings hidden.",
            "Drop blue dots at 9, 10, 11 on the upper ruler in order.",
            "Stack three amber dots at 12 on the lower ruler.",
            "Draw mean markers at 10 and 12 and bracket the 2 m/s² shift.",
        ],
        "data": "synthetic: constant reference and two sets of three trials",
        "rationale": "The moving dots show the two error patterns before students have to name them.",
        "talk": [
            "Watch where each new reading lands.",
            "A varies around the reference. B repeats a value two units high.",
            "Random error varies across trials. A systematic error can persist across repeats.",
            "Three trials illustrate these patterns. More trials help establish them.",
        ],
        "plan_refs": ["4.1.2","4.1.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "precision-test",
        "topic": 1,
        "kind": "check",
        "concept": "accuracy",
        "stage": "Evaluate",
        "format": "L",
        "minutes": 1,
        "headline": "Which sensor is precise but inaccurate?",
        "text": ["Example"],
        "labels": ["Reference 10 m/s²","A: 9, 10, 11","B: 12, 12, 12"],
        "visual": "Two choice strips with the previous readings and an empty answer seal on each.",
        "animation": [
            "Present the two sets without mean markers and wait for a vote before revealing either "
            "answer.",
            "Stamp B with a narrow bracket around its three identical values.",
            "Slide a reference tick from 10 to 12 to measure the bias.",
        ],
        "data": "synthetic: bench trials",
        "rationale": (
            "Students must distinguish spread from distance to the reference while the trials are "
            "fresh."
        ),
        "talk": [
            "Vote for one sensor.",
            "B has zero spread here and a positive bias of 2 m/s².",
            "A has the correct mean but individual errors of one unit occur.",
            "What if we average more measurements?",
        ],
        "plan_refs": ["4.1.2","LO1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "error-test",
        "topic": 1,
        "kind": "check",
        "concept": "accuracy",
        "stage": "Evaluate",
        "format": "V",
        "minutes": 2,
        "headline": "Which error can averaging reduce?",
        "text": ["Example"],
        "labels": ["Random scatter","Fixed bias"],
        "visual": (
            "Two vertical scales from 8 to 13 m/s² with reference lines at 10 and the same three "
            "readings on each."
        ),
        "animation": [
            "Start with three separate readings on each scale, with the blue reference fixed at 10.",
            "Move the left readings to their mean of 10 and hold the reference line.",
            "Merge the right readings at 12 and retain the gap to 10.",
        ],
        "data": "synthetic: bench trials",
        "rationale": "The two averages expose why repeating a miscalibrated measurement is insufficient.",
        "talk": [
            "Predict where each mean lands.",
            "Independent zero-mean noise tends to average down. The fixed bias stays at 2 m/s².",
            "Correlated errors can persist too.",
            "Now inspect noise on a moving motor.",
        ],
        "plan_refs": ["4.1.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "motor-trace",
        "topic": 1,
        "kind": "signal",
        "concept": "accuracy",
        "stage": "Explore",
        "format": "H",
        "minutes": 1.5,
        "headline": "Noise moves samples away from the ideal vibration.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)","Ideal","Recorded"],
        "visual": "Full-width 0–200 ms plot from −1.2 to 1.2 m/s². Thin grey sine and blue dots every 2 ms.",
        "animation": [
            "Draw the grey first cycle from 0 to 40 ms.",
            "Place the first 21 blue dots over it and magnify the vertical difference at 10 ms.",
            "Continue both traces to 200 ms and count five cycles.",
        ],
        "data": "synthetic: A, no added fault",
        "rationale": "The first cycle establishes the scale of ordinary variation before a spike is introduced.",
        "talk": [
            "Follow the housing at 1500 revolutions per minute.",
            "One cycle per revolution gives 25 Hz. At 500 samples per second we get 20 intervals per "
            "cycle. The simulated noise has a standard deviation of 0.05 m/s².",
            "At 10 ms the ideal peak is 1 and the sample is 0.935 m/s².",
            "How large is the noise across the whole record?",
        ],
        "plan_refs": ["4.1.6","4.1.1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "power-ratio",
        "topic": 1,
        "kind": "method",
        "concept": "accuracy",
        "stage": "Apply",
        "format": "S",
        "minutes": 3,
        "headline": "SNR compares signal power with noise power.",
        "text": ["Example","SNR = 10 log₁₀(Pₛ / Pₙ)","100 / 1 → 20 dB"],
        "labels": ["Signal","Noise"],
        "visual": "Two horizontal bars on a common 0–100 power scale with a stacked fraction below.",
        "animation": [
            "Show a blue bar extending to 100 and an amber bar to 1 on the same scale, with the "
            "fraction hidden below.",
            "Move their values into the numerator and denominator of the fraction.",
            "Replace the ratio by 10² and underline the exponent.",
            "Multiply the exponent by 10 to reveal 20 dB.",
        ],
        "data": "synthetic: illustrative powers in matching units and A indices 0–99",
        "rationale": "A simple power ratio makes the decibel conversion accessible before using the motor data.",
        "talk": [
            "Compare mean squares in matching units.",
            "The base-ten logarithm of 100 is 2. Multiplying by 10 gives 20 dB.",
            "For the first 100 motor samples the ideal mean square is 0.5 and the noise mean square "
            "is about 0.00150 in squared acceleration units.",
            "That gives 25.23 dB. Here we know the ideal signal because we simulated it.",
            "A high ratio alone cannot certify calibration.",
        ],
        "plan_refs": ["4.1.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "fault-hunt",
        "topic": 1,
        "kind": "apply",
        "concept": "accuracy",
        "stage": "Explore",
        "format": "L",
        "minutes": 2,
        "headline": "Seven faults hide in these two records.",
        "text": ["Simulation","Mark each suspect position."],
        "labels": ["Motor (m/s²)","Time (ms)","Room (°C)","Time (h)"],
        "visual": (
            "Stack A at 0–40 ms, −1.5 to 3.5 m/s² above B at 0–24 h, 20–31 °C. Show a small ledger "
            "for coincident and invalid entries. Add a timing inset with three ticks at 11:50, 12:05 "
            "and 12:10."
        ),
        "animation": [
            "Start with unmarked traces and ledger entries 4, 4, 6, 8 ms. Show a dash in the last "
            "value cell.",
            "Circle the repeated 4 ms and cross the invalid 8 ms entry. Bracket the hole at 10 ms.",
            "Ring the isolated 24 ms spike and underline the flat negative peak.",
            "Reveal a grey room reference, mark the growing separation and expand the noon clock "
            "inset to show the late sample.",
        ],
        "data": (
            "synthetic: A duplicate index 2, invalid 4, missing 5, index 12 set to 3, clip other "
            "values at ±0.8. B add 0.1 °C/h and delay index 72 by 5 min"
        ),
        "rationale": "Students must inspect both the values and their timing before learning repairs.",
        "talk": [
            "Find seven faults with a partner.",
            "Two identical records at 4 ms suggest a duplicate. The invalid entry has no usable "
            "value. The absent 10 ms sample leaves a gap.",
            "The spike and flat trough need different explanations.",
            "The room reference reveals drift. Zoom in on the clock to see the timing fault.",
        ],
        "plan_refs": ["4.1.6","4.2.1","4.2.2","4.2.3","4.2.4","4.2.5","4.2.6","4.2.7","LO1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "clock",
        "topic": 1,
        "kind": "check",
        "concept": "accuracy",
        "stage": "Apply",
        "format": "C",
        "minutes": 1.5,
        "headline": "Which intervals break the ten-minute schedule?",
        "text": ["Simulation"],
        "labels": ["11:50","12:05","12:10"],
        "visual": "A room logger strip with three timestamp cells and space above each interval for a bracket.",
        "animation": [
            "Display the three clock stamps with equal cell widths.",
            "Stretch the first bracket to 15 minutes on a 0–20 minute ruler.",
            "Add the second bracket of 5 minutes and compare both with a dashed 10-minute mark.",
        ],
        "data": "synthetic: B index 72 delayed 5 min",
        "rationale": "The clock exercise shows how a late sample can resemble a missing one.",
        "talk": [
            "Subtract adjacent times. Check whether the duplicate at 4 ms in the motor ledger is a "
            "repeated packet before keeping one copy.",
            "Both intervals break the schedule. They span 15 and 5 minutes.",
            "Check whether the clock or the actual acquisition was late before moving a value.",
            "A regular row count can hide irregular timing.",
        ],
        "plan_refs": ["4.2.7","4.1.3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "saturation",
        "topic": 1,
        "kind": "limits",
        "concept": "accuracy",
        "stage": "Evaluate",
        "format": "I",
        "minutes": 1.5,
        "headline": "Clipping hides the true height of a peak.",
        "text": ["Simulation"],
        "labels": ["Limit 0.8 m/s²","Input","Output"],
        "visual": "An accelerometer range dial from 0 to 1.2 m/s² beside a display that stops at 0.8.",
        "animation": [
            "Set both needles at 0.6 m/s² on the two dials and mark the display limit with a black "
            "stop.",
            "Advance the input to 0.9 while the display stops at 0.8.",
            "Advance the input to 1.2 and hold the output at the same limit.",
        ],
        "data": "synthetic: illustrative inputs and saturation at 0.8 m/s²",
        "rationale": "Two inputs with the same output make the loss of information concrete.",
        "talk": [
            "What was the input when the display read 0.8?",
            "Both 0.9 and 1.2 give that reading. Saturation clips the peak.",
            "A model might estimate the missing height. Exact recovery from the clipped value is "
            "impossible.",
            "Compare the shape before and after overload.",
        ],
        "plan_refs": ["4.2.6","4.1.3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "range-test",
        "topic": 1,
        "kind": "before_after",
        "concept": "accuracy",
        "stage": "Evaluate",
        "format": "V",
        "minutes": 2,
        "headline": "A wider range preserves the peaks on a new recording.",
        "text": ["Simulation","Repeat the same motion."],
        "labels": ["Time (ms)","Acceleration (m/s²)","Narrow range","Wide range"],
        "visual": (
            "Two 0–40 ms plots on identical −1.2 to 1.2 m/s² axes. Upper blue dots clipped at ±0.8, "
            "lower dots show the same simulated input at ±1.2."
        ),
        "animation": [
            "Show the flat upper and lower runs on the narrow-range plot.",
            "Draw the wide-range samples below with matching time ticks.",
            "Link the two 30 ms samples vertically and mark the lost depth between −0.8 and −1.043.",
        ],
        "data": "synthetic: A indices 0–20, simulated repeat with identical input and limits ±0.8 and ±1.2",
        "rationale": (
            "A controlled repeat shows the benefit of changing the instrument range without implying "
            "recovery from the old record."
        ),
        "talk": [
            "Imagine repeating the experiment with a larger range.",
            "At 30 ms the narrow display stopped at −0.8. The wider instrument records −1.043 m/s².",
            "The first recording lost the depth of that trough. A wider range may cost resolution for "
            "a fixed bit depth.",
            "Next consider a hole with no reading at all.",
        ],
        "plan_refs": ["4.2.6","LO3"],
        "evidence": [],
        "controls": "",
    },
]

topic_2 = [
    {
        "id": "gaps",
        "topic": 2,
        "kind": "outline",
        "concept": "",
        "stage": "Understand",
        "format": "G",
        "minutes": 0.5,
        "headline": "Find and fill gaps",
        "text": ["Mark missing times and keep estimates visible."],
        "labels": [],
        "visual": "Blue panel with target and broken line at full strength, future cards at 40%.",
        "animation": [
            "Show the target and gap cards together.",
            "Open the gap between the two blue dots on the second card.",
        ],
        "data": "illustration",
        "rationale": "The broken line links the fault hunt to a choice of estimates.",
        "talk": ["Start with the empty slot.","Which neighbours can we use?","Keep track of what we invent."],
        "plan_refs": ["4.3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "bridge",
        "topic": 2,
        "kind": "analogy",
        "concept": "gap",
        "stage": "Understand",
        "format": "M",
        "minutes": 1,
        "headline": "A missing tile leaves several ways across.",
        "text": [],
        "labels": ["Last tile","Next tile"],
        "visual": (
            "A side view of a tiled path with a low blue tile on the left, a high blue tile on the "
            "right and an empty socket."
        ),
        "animation": [
            "Show the empty socket between the two blue tiles with the amber tile waiting beside the "
            "lower one.",
            "Slide a hollow amber tile from the left into the gap at the lower height.",
            "Lift it to the right height, then lower it halfway between the two.",
        ],
        "data": "illustration",
        "rationale": (
            "The socket represents a missing time, tile heights represent samples and the movable "
            "tile represents a fill."
        ),
        "talk": [
            "Where would you put the missing tile?",
            "Copying either neighbour or choosing an intermediate height gives different paths.",
            "A builder can choose a tile. A sensor had one actual value at the missing instant.",
            "Find the empty slots in the motor record.",
        ],
        "plan_refs": ["4.3.1","4.3.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "missing-peak",
        "topic": 2,
        "kind": "signal",
        "concept": "gap",
        "stage": "Explore",
        "format": "H",
        "minutes": 1,
        "headline": "Two missing samples hide the motor peak.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)"],
        "visual": "Blue samples from 0 to 20 ms, vertical range 0 to 1.2 m/s². Leave 10 and 12 ms blank.",
        "animation": [
            "Draw blue dots up to 8 ms at 2 ms intervals, starting at the left edge of the plot.",
            "Jump to 14 ms and continue to 20 ms.",
            "Drop hollow amber ticks at 10 and 12 ms onto the time axis.",
        ],
        "data": "synthetic: A missing indices 5 and 6",
        "rationale": "The expected grid distinguishes a missing measurement from a zero reading.",
        "talk": [
            "Count the expected times between 8 and 14 ms.",
            "At 500 samples per second the spacing is 2 ms. Two values are missing.",
            "A blank plot location carries no amplitude information.",
            "Choose a path across the gap.",
        ],
        "plan_refs": ["4.3.1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "straight-fill",
        "topic": 2,
        "kind": "method",
        "concept": "gap",
        "stage": "Apply",
        "format": "S",
        "minutes": 2,
        "headline": "Linear interpolation divides the change into equal steps.",
        "text": ["Simulation","0.854 → 0.793 m/s²","Three steps of −0.020 m/s²"],
        "labels": ["8 ms","14 ms"],
        "visual": "A zoomed 8–14 ms plot from 0.75 to 0.90 m/s² with a step ruler below.",
        "animation": [
            "Show blue endpoints at 0.854 and 0.793 m/s² on the upper plot. Leave the horizontal "
            "ruler underneath unmarked until the chord appears.",
            "Draw the amber chord between them.",
            "Divide the horizontal ruler into three 2 ms intervals.",
            "Drop guides from the chord at 10 and 12 ms to place the estimates.",
        ],
        "data": "synthetic: A indices 5–6 absent, endpoints 4 and 7",
        "rationale": "Counting intervals avoids dividing by the number of missing samples.",
        "talk": [
            "How many steps connect four positions?",
            "The change is about −0.0603 m/s². Divide by three to get −0.0201 per step.",
            "Using unrounded readings gives 0.833 and 0.813 m/s².",
            "Now reveal the observations we hid.",
        ],
        "plan_refs": ["4.3.3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "peak-loss",
        "topic": 2,
        "kind": "before_after",
        "concept": "gap",
        "stage": "Evaluate",
        "format": "V",
        "minutes": 1.5,
        "headline": "The straight fill misses the top of the wave.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)","Gap","Filled"],
        "visual": (
            "Stack two 0–20 ms plots from 0 to 1.2 m/s². Keep the same blue dots and use hollow amber "
            "estimates below."
        ),
        "animation": [
            "Show the upper gap and the lower interpolated chord with hollow amber dots at 10 and 12 "
            "ms.",
            "Restore the withheld values as grey crosses at 10 and 12 ms below.",
            "Bracket the difference between 0.957 and 0.813 at 12 ms.",
        ],
        "data": "synthetic: A indices 5–6 replaced by chord estimates",
        "rationale": "The held-out samples expose the lost peak despite a plausible-looking repair.",
        "talk": [
            "Which sample suffers the larger error?",
            "At 10 ms the original was 0.935. At 12 ms it was 0.957 m/s².",
            "The second estimate is about 0.144 m/s² too low. The ideal sine peaks at 10 ms.",
            "Compare alternatives on a simpler record.",
        ],
        "plan_refs": ["4.3.3","4.3.5","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "fill-choices",
        "topic": 2,
        "kind": "method",
        "concept": "gap",
        "stage": "Apply",
        "format": "G",
        "minutes": 2,
        "headline": "Each fill uses different information.",
        "text": ["Example","2, 2, □, 6, 10"],
        "labels": ["Forward 2","Backward 6","Linear 4","Mean 5","Median 4"],
        "visual": (
            "A central five-slot strip with five compact answer cards below. Use matching outlines on "
            "the source slots."
        ),
        "animation": [
            "Show the five slots with the middle one empty.",
            "Trace the left and right neighbours separately into the forward and backward cards.",
            "Join 2 and 6 with a midpoint mark feeding the linear card.",
            "Group all four readings into the mean card and bracket the middle pair for the median.",
        ],
        "data": "synthetic: equally spaced teaching values, index 2 missing",
        "rationale": "The same blank makes the difference between local and whole-record assumptions visible.",
        "talk": [
            "What information is available as the gap occurs?",
            "Forward fill uses the last known 2. Backward fill waits for 6. The midpoint is 4.",
            "The four observed values sum to 20, giving mean 5. The middle two give median 4.",
            "The matching fours have different justifications. A typical value can flatten a changing "
            "signal.",
        ],
        "plan_refs": ["4.3.2","4.3.3","4.3.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "noon-gap",
        "topic": 2,
        "kind": "limits",
        "concept": "gap",
        "stage": "Evaluate",
        "format": "H",
        "minutes": 1,
        "headline": "A long gap can hide a whole temperature maximum.",
        "text": ["Simulation"],
        "labels": ["Time (h)","Temperature (°C)","Estimate"],
        "visual": "A room plot from 0 to 24 h and 20 to 28 °C with blue endpoints at 8 and 16 h.",
        "animation": [
            "Show the morning and evening observations around the blank interval. Stop the blue trace "
            "at 8 h and restart at 16 h.",
            "Draw the amber chord between 25.44 and 25.37 °C.",
            "Reveal the withheld readings in grey, including 26.95 °C at noon.",
        ],
        "data": "synthetic: B indices 49–95 absent, 47 missing readings",
        "rationale": (
            "The room example shows why a gentle signal can still defeat interpolation over a long "
            "interval."
        ),
        "talk": [
            "Would a straight line be safe for a heat alarm?",
            "The noon estimate is about 25.40 °C. The withheld reading is 26.95 °C.",
            "An alarm at 26 °C would miss that crossing.",
            "Keep the gap visible when the decision depends on the peak.",
        ],
        "plan_refs": ["4.3.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "gap-decision",
        "topic": 2,
        "kind": "check",
        "concept": "gap",
        "stage": "Evaluate",
        "format": "L",
        "minutes": 1,
        "headline": "Would you use the filled record to rule out overheating?",
        "text": ["Simulation","Alarm at 26 °C"],
        "labels": ["8 h","16 h"],
        "visual": (
            "A two-choice card above a 20–28 °C gauge with a threshold at 26 and an estimated noon "
            "marker."
        ),
        "animation": [
            "Show the estimated marker at 25.40 below the black alarm line and wait for a decision.",
            "Move a hollow marker above 26 to show a possible hidden crossing.",
            "Reveal the actual withheld noon dot at 26.95 and mark the alarm.",
        ],
        "data": "synthetic: B indices 49–95 withheld, teaching alarm threshold",
        "rationale": (
            "The question tests whether students can separate a plausible estimate from evidence for "
            "a safety decision."
        ),
        "talk": [
            "Choose yes or no.",
            "No. The estimates cannot rule out a peak in the gap.",
            "Request independent readings or report uncertainty.",
            "Next inspect an observation that looks too large.",
        ],
        "plan_refs": ["4.3.5","LO2"],
        "evidence": [],
        "controls": "",
    },
]

topic_3 = [
    {
        "id": "outliers",
        "topic": 3,
        "kind": "outline",
        "concept": "",
        "stage": "Understand",
        "format": "G",
        "minutes": 0.5,
        "headline": "Investigate outliers",
        "text": ["Flag unusual values. Check the cause before replacing a reading."],
        "labels": [],
        "visual": "Blue panel with first three cards strong and last two pale at 40%.",
        "animation": [
            "Show the three active cards.",
            "Raise the centre dot on the third card above its neighbours.",
        ],
        "data": "illustration",
        "rationale": "A single high dot introduces the distinction between detection and repair.",
        "talk": ["Now the reading exists.","What makes it suspicious?","Test several rules on one peak."],
        "plan_refs": ["4.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "parcel",
        "topic": 3,
        "kind": "analogy",
        "concept": "spike",
        "stage": "Understand",
        "format": "M",
        "minutes": 0.5,
        "headline": "A heavy parcel deserves a second look.",
        "text": [],
        "labels": ["Scale","Order slip"],
        "visual": "A parcel on a blue scale with an amber warning lamp and a folded order slip.",
        "animation": [
            "Show the parcel on the blue scale as the amber lamp lights. Keep the order slip folded "
            "beside it.",
            "Unfold the slip to show a drawing of a heavy motor.",
            "Leave the parcel on the scale while the warning lamp dims.",
        ],
        "data": "illustration",
        "rationale": (
            "The parcel is a sample, the lamp a flag and the slip independent evidence of a genuine "
            "event."
        ),
        "talk": [
            "Would you reject this delivery?",
            "The order explains the weight. A sensor may lack such a clear explanation.",
            "Look for evidence outside the trace.",
        ],
        "plan_refs": ["4.4.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "spike-window",
        "topic": 3,
        "kind": "signal",
        "concept": "spike",
        "stage": "Explore",
        "format": "H",
        "minutes": 1,
        "headline": "One motor sample rises far above its neighbours.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)","24 ms"],
        "visual": (
            "Nine blue dots on 16–32 ms and −1.5 to 3.5 m/s² axes. Use an amber triangle for the "
            "centre sample. Show the nine values in a separate strip underneath, rounded to three "
            "decimals."
        ),
        "animation": [
            "Plot the first four blue dots from 16 to 22 ms and leave the centre position empty.",
            "Lift the centre triangle to 3 m/s² at 24 ms.",
            "Draw the remaining four dots and enclose all nine in a window.",
        ],
        "data": "synthetic: A indices 8–16, index 12 replaced by 3 m/s²",
        "rationale": "The fixed window gives every detection rule the same observations.",
        "talk": [
            "Where would you look first? Read the nine values in order, rounded to three decimals.",
            "The sudden rise could be an impact or a bad reading.",
            "Keep all nine values for the next tests. The centre is the candidate.",
            "Begin with a physical limit.",
        ],
        "plan_refs": ["4.2.4","4.4.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "threshold",
        "topic": 3,
        "kind": "method",
        "concept": "spike",
        "stage": "Apply",
        "format": "I",
        "minutes": 0.5,
        "headline": "A fixed limit flags the motor spike.",
        "text": ["Simulation","Flag magnitudes above 2 m/s²."],
        "labels": ["Reading 3 m/s²"],
        "visual": "A vertical instrument scale from −4 to 4 m/s² with two black stops at ±2.",
        "animation": [
            "Show the stops and a blue needle at zero.",
            "Move the needle up to 3 and light the amber warning above the upper stop.",
        ],
        "data": "synthetic: A index 12 set to 3, illustrative threshold ±2",
        "rationale": "A physical threshold gives a simple comparison for the statistical rules.",
        "talk": [
            "Suppose normal operation stays within two units.",
            "Three exceeds two, so flag it. An impact may also exceed the limit.",
            "What if we estimate the limit from this window?",
        ],
        "plan_refs": ["4.4.1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "self-masking",
        "topic": 3,
        "kind": "method",
        "concept": "spike",
        "stage": "Explore",
        "format": "S",
        "minutes": 1.5,
        "headline": "A spike can inflate its own standard deviation.",
        "text": ["Simulation","z = (x − mean) / SD","(3 + 0.003) / 1.196 ≈ 2.51"],
        "labels": ["Mean","Three SDs"],
        "visual": (
            "A −4 to 4 m/s² ruler with the nine samples and a moving band around the mean. Display "
            "the nine rounded values 0.587, 0.266, 0.044, −0.270, 3, −0.753, −0.928, −1.043, −0.933."
        ),
        "animation": [
            "Show eight blue values and their mean near −0.38 on the ruler. Leave the centre sample "
            "out and mark the smaller spread with a narrow bracket.",
            "Add the amber 3 and move the centre to −0.003.",
            "Expand the band to three population standard deviations on each side.",
            "Place the 2.51 score inside the three-unit cutoff.",
        ],
        "data": "synthetic: A indices 8–16 with index 12 set to 3, population SD",
        "rationale": "The widening band shows why an extreme point can mask itself.",
        "talk": [
            "Use the mean and population standard deviation of all nine values.",
            "The spike pulls the mean up and increases the spread. Divide its distance from the mean "
            "by 1.196.",
            "The score is only 2.51. A rule requiring an absolute score above three misses it.",
            "Try a spread based on ranks.",
        ],
        "plan_refs": ["4.4.2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "quartiles",
        "topic": 3,
        "kind": "method",
        "concept": "spike",
        "stage": "Apply",
        "format": "C",
        "minutes": 1.5,
        "headline": "The middle half gives a narrower upper fence.",
        "text": ["Simulation","IQR = 0.266 − (−0.928) ≈ 1.194","Upper fence ≈ 2.057 m/s²"],
        "labels": ["Q1","Q3","Spike"],
        "visual": (
            "Nine sorted values on a vertical strip with quartile brackets and a fence to the right. "
            "Show 0.587, 0.266, 0.044, −0.270, 3, −0.753, −0.928, −1.043, −0.933 before sorting."
        ),
        "animation": [
            "Show the nine values in time order in a vertical column. Keep the amber 3 in the fifth "
            "slot and leave the quartile marks hidden.",
            "Sort them from −1.043 to 3 and mark ranks three and seven.",
            "Bracket the middle half and extend the bracket by 1.5 IQR above Q3.",
            "Ring the 3 above the fence.",
        ],
        "data": "synthetic: A indices 8–16 with index 12 set to 3, linear percentiles",
        "rationale": (
            "Sorting shows which readings determine the spread and why the largest value has little "
            "influence here."
        ),
        "talk": [
            "Use the 25th and 75th percentiles, ranks three and seven here.",
            "Subtract Q1 from Q3. Add one and a half times that range to Q3 for the upper fence.",
            "The lower fence is Q1 minus the same distance. Three exceeds the upper fence.",
            "Now compare distances from the local median.",
        ],
        "plan_refs": ["4.4.3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "local-median",
        "topic": 3,
        "kind": "method",
        "concept": "spike",
        "stage": "Apply",
        "format": "S",
        "minutes": 2,
        "headline": "Hampel tests distance from the local median.",
        "text": ["Simulation","MAD ≈ 0.658","Limit = 3 × 1.4826 × MAD ≈ 2.925 m/s²"],
        "labels": ["Median −0.270","Distance 3.270"],
        "visual": (
            "Place nine points on a −1.5 to 3.5 m/s² ruler above a 0–3.5 m/s² distance ruler. Use the "
            "same nine readings at 16–32 ms, with the centre at 3 m/s²."
        ),
        "animation": [
            "Mark the middle ranked value at −0.270 on the upper ruler. Draw a vertical guide from it "
            "to the distance scale below.",
            "Move each point to its absolute distance from that median on the lower ruler.",
            "Circle the fifth distance at 0.658 and expand a bracket to 2.925.",
            "Mark the candidate at 3.270 beyond the bracket.",
        ],
        "data": "synthetic: A indices 8–16 with index 12 set to 3, nine-point centred window",
        "rationale": (
            "A distance ruler distinguishes median absolute deviation from the distance of the "
            "candidate itself."
        ),
        "talk": [
            "Take the median of the nine absolute distances. That is MAD. The fifth distance is from "
            "−0.928 to −0.270, about 0.658 m/s².",
            "For Gaussian noise 1.4826 converts MAD to an estimate of standard deviation. Use three "
            "times that estimate here.",
            "Using unrounded values, 3.270 exceeds 2.925. Flag the centre.",
            "A steep wave can itself increase local spread. Check the cause.",
        ],
        "plan_refs": ["4.4.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "repair",
        "topic": 3,
        "kind": "before_after",
        "concept": "spike",
        "stage": "Apply",
        "format": "V",
        "minutes": 1,
        "headline": "A local median can replace a confirmed bad sample.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)","Original","Repaired"],
        "visual": (
            "Two 16–32 ms plots from −1.5 to 3.5 m/s². Use solid blue observations and a hollow amber "
            "replacement."
        ),
        "animation": [
            "Show the same nine samples on both plots and highlight the two centre dots with amber "
            "rings.",
            "Move only the lower centre from 3 to −0.270 and leave a hollow marker.",
            "Add a grey cross at −0.584 for the withheld original.",
        ],
        "data": "synthetic: A index 12 set to 3 then replaced by median of indices 8–16",
        "rationale": "The hidden truth shows the cost of using a robust estimate on a sloping wave.",
        "talk": [
            "Here we injected the fault ourselves.",
            "Replace only that centre value. The median is about 0.314 m/s² above the original "
            "reading.",
            "We lost the exact local shape. Keep the raw version and the repair flag.",
            "Which rule would you choose?",
        ],
        "plan_refs": ["4.4.4","4.4.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "rule-choice",
        "topic": 3,
        "kind": "limits",
        "concept": "spike",
        "stage": "Evaluate",
        "format": "G",
        "minutes": 0.5,
        "headline": "The rules disagree on the same spike.",
        "text": ["Simulation"],
        "labels": ["Threshold flags","Z-score misses","IQR flags","Hampel flags"],
        "visual": (
            "Four cards around a central amber triangle marked 3 m/s². Use check marks for flags and "
            "a dash for a miss."
        ),
        "animation": [
            "Show the amber triangle at 3 m/s² in the centre. Place two empty result cards above it "
            "and two below it, each named for one rule.",
            "Mark the threshold and z-score results together.",
            "Stamp the two rank-based results and underline their shared flag.",
        ],
        "data": "synthetic: A index 12 set to 3 in window 8–16",
        "rationale": "The common input lets students compare rules without changing the evidence.",
        "talk": [
            "Choose a known physical limit when one exists.",
            "IQR suits a comparable group. Hampel uses a local window. A z-score works better with a "
            "trustworthy reference spread.",
            "All four require interpretation.",
        ],
        "plan_refs": ["4.4.1","4.4.2","4.4.3","4.4.4","LO2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "impact",
        "topic": 3,
        "kind": "check",
        "concept": "spike",
        "stage": "Evaluate",
        "format": "L",
        "minutes": 1,
        "headline": "Would you replace a spike during a logged impact?",
        "text": ["Example"],
        "labels": ["Impact log","Motor sample"],
        "visual": "A maintenance ticket and a motor event marker aligned on a 0–40 ms strip.",
        "animation": [
            "Show the spike at 24 ms and ask for a vote before bringing the maintenance ticket into "
            "view.",
            "Slide the impact ticket to the same time mark.",
            "Pin a flag beside the spike and keep the original height.",
        ],
        "data": "synthetic: A index 12 set to 3, hypothetical impact at 24 ms",
        "rationale": "The independent log reverses the repair decision while the numerical flag stays the same.",
        "talk": [
            "What changed since the repair example?",
            "Keep the spike and investigate. The log supports a real impact, although coincidence "
            "alone cannot prove it.",
            "After the break we look at errors that persist across many samples.",
        ],
        "plan_refs": ["4.4.5","LO2"],
        "evidence": [],
        "controls": "",
    },
]

topic_4 = [
    {
        "id": "baseline",
        "topic": 4,
        "kind": "outline",
        "concept": "",
        "stage": "Understand",
        "format": "G",
        "minutes": 0.5,
        "headline": "Correct the baseline",
        "text": ["Use a reference to justify what you subtract. Protect real changes."],
        "labels": [],
        "visual": "Blue panel with four full-strength cards and the final dial at 40%.",
        "animation": ["Show the first four cards.","Tilt the ruler on the fourth card above its level guide."],
        "data": "illustration",
        "rationale": "The tilted ruler introduces errors that change slowly across a record.",
        "talk": [
            "Return to the 21° sensor offset.",
            "What if the error changes over time?",
            "Start with a fixed shift.",
        ],
        "plan_refs": ["4.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "tare",
        "topic": 4,
        "kind": "analogy",
        "concept": "baseline",
        "stage": "Understand",
        "format": "M",
        "minutes": 1,
        "headline": "A scale can start above zero.",
        "text": [],
        "labels": ["Empty pan","Loaded pan"],
        "visual": (
            "A kitchen scale with a blue pan, an amber pointer and a grey zero tick. Use an "
            "illustrative 0–5 kg dial."
        ),
        "animation": [
            "Show the empty pan with the needle at 1 kg and the grey zero tick one division to its "
            "left.",
            "Load a 2 kg weight and move the needle to 3 kg.",
            "Turn the zero adjustment back one division and settle at 2 kg.",
        ],
        "data": "synthetic: kitchen scale with 1 kg offset",
        "rationale": (
            "The empty pan is a reference, the weight is the wanted signal and the starting error is "
            "the sensor offset."
        ),
        "talk": [
            "What should an empty pan read?",
            "The extra kilogram follows the load. Subtract it from every reading.",
            "A running motor may have no known zero during operation. Find a separate reference.",
        ],
        "plan_refs": ["4.5.1","4.5.6"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "zero-reference",
        "topic": 4,
        "kind": "goal",
        "concept": "baseline",
        "stage": "Understand",
        "format": "I",
        "minutes": 1,
        "headline": "A robot needs a known position to check its sensor.",
        "text": ["Example"],
        "labels": ["Physical stop","Encoder"],
        "visual": "A robot arm against a marked horizontal stop with a digital encoder display above the pivot.",
        "animation": [
            "Show the arm resting against the horizontal zero stop. Keep the encoder display above "
            "the pivot dark.",
            "Light the encoder display at 2° while the arm stays fixed.",
            "Rotate the arm by 10° and advance the encoder to 12°.",
        ],
        "data": "synthetic: robot encoder offset +2°",
        "rationale": "The stop plays the role of the empty pan and gives a practical calibration test.",
        "talk": [
            "What angle should the controller receive?",
            "At the known stop the sensor reads two degrees high. The next position shows the same "
            "error.",
            "Check several positions before assuming a constant offset.",
            "Now transfer that idea to acceleration.",
        ],
        "plan_refs": ["4.7.2","4.5.6"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "offset-trace",
        "topic": 4,
        "kind": "signal",
        "concept": "baseline",
        "stage": "Explore",
        "format": "H",
        "minutes": 1,
        "headline": "A constant offset lifts the entire motor record.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)","Offset +0.5 m/s²"],
        "visual": "A 0–200 ms plot from −1.5 to 2 m/s² with a grey ideal sine and blue samples.",
        "animation": [
            "Draw the ideal sine and the noisy samples across five cycles.",
            "Lift all blue samples together by 0.5 m/s² and leave the grey line fixed.",
            "Show equal vertical arrows at 10 and 30 ms between the original and shifted samples.",
        ],
        "data": "synthetic: A add 0.5 m/s² at indices 0–100",
        "rationale": "A common translation distinguishes offset from a change in vibration amplitude.",
        "talk": [
            "Look at the peaks and troughs together.",
            "The entire record moves up by the same amount. The peak-to-peak range stays the same.",
            "Noise still moves individual dots away from the ideal curve.",
            "Suppose a separate zero test confirms the shift.",
        ],
        "plan_refs": ["4.5.1","4.5.6"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "subtract",
        "topic": 4,
        "kind": "method",
        "concept": "baseline",
        "stage": "Apply",
        "format": "S",
        "minutes": 1,
        "headline": "Subtract the measured offset from each sample.",
        "text": ["Simulation","1.435 − 0.500 = 0.935 m/s²"],
        "labels": ["Measured","Offset","Corrected"],
        "visual": (
            "A vertical acceleration ruler from 0 to 1.6 m/s² with a blue dot and an amber "
            "subtraction bracket."
        ),
        "animation": [
            "Show the reading at 1.435 on the vertical ruler. Place a blue dot beside the tick and "
            "leave room below for the correction bracket.",
            "Attach a bracket of length 0.500 below it.",
            "Slide the dot down to 0.935 and reveal the subtraction.",
            "Repeat the downward shift on a second dot at 0.544 to reach 0.044.",
        ],
        "data": "synthetic: A indices 5 and 10 with +0.5 m/s² offset",
        "rationale": (
            "One worked reading establishes the direction of subtraction before the whole trace "
            "changes."
        ),
        "talk": [
            "Start with the 10 ms sample.",
            "Take away the measured half unit. The result is 0.935 m/s².",
            "At 20 ms the same subtraction leaves about 0.044. The residual is part of the noisy "
            "reading.",
            "Apply the operation everywhere.",
        ],
        "plan_refs": ["4.5.3","4.5.6"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "offset-result",
        "topic": 4,
        "kind": "before_after",
        "concept": "baseline",
        "stage": "Apply",
        "format": "V",
        "minutes": 1,
        "headline": "Offset correction keeps the vibration pattern.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)","Raw","Corrected"],
        "visual": "Two 0–200 ms plots from −1.5 to 2 m/s² with identical zero lines and grey ideal curves.",
        "animation": [
            "Show the shifted trace on top and copy it below.",
            "Move only the lower trace down by 0.5 m/s².",
            "Mark both peaks at 10 ms and show the remaining gap to the ideal value of 1.",
        ],
        "data": "synthetic: A add then subtract 0.5 m/s² everywhere",
        "rationale": "The two scales show exactly which component was removed and which error remains.",
        "talk": [
            "What changed in the lower plot?",
            "The offset disappeared. The same noise and five cycles remain.",
            "We removed half a unit from every reading. A real constant component would also be lost "
            "if the offset estimate were wrong.",
            "Consider using the mean instead.",
        ],
        "plan_refs": ["4.5.3","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "mean-removal",
        "topic": 4,
        "kind": "method",
        "concept": "baseline",
        "stage": "Apply",
        "format": "C",
        "minutes": 1,
        "headline": "Mean removal centres the values on zero.",
        "text": ["Example","Mean = 4"],
        "labels": ["Before","After"],
        "visual": "Three cells show 2, 4, 6 above an empty row of three cells. A bracket spans the top row.",
        "animation": [
            "Show 2, 4, 6 in the top row. Leave the lower cells empty and place the sum bracket above "
            "the three readings.",
            "Move their sum of 12 into a division by three and display 4.",
            "Subtract 4 from each cell to reveal −2, 0, 2.",
            "Group the lower cells to show their sum of zero.",
        ],
        "data": "synthetic: three illustrative readings",
        "rationale": "The arithmetic makes the operation explicit before asking whether centring is justified.",
        "talk": [
            "Add the three values and divide by three.",
            "Subtracting four gives minus two, zero and two. The new mean is zero.",
            "We have discarded the original level unless we save it.",
            "What if the level itself matters?",
        ],
        "plan_refs": ["4.5.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "mean-test",
        "topic": 4,
        "kind": "check",
        "concept": "baseline",
        "stage": "Evaluate",
        "format": "L",
        "minutes": 1,
        "headline": "Should we subtract the mean from a room temperature alarm?",
        "text": ["Example","Readings 22, 24, 26 °C","Alarm at 25 °C"],
        "labels": ["Original","Centred"],
        "visual": "A thermometer strip from 20 to 28 °C and three empty answer cells below.",
        "animation": [
            "Show the readings on the thermometer strip with the threshold at 25 °C and let students "
            "vote.",
            "Mark the 26 °C crossing above the alarm line.",
            "Fill the cells with −2, 0, 2 and show the original threshold moving to +1 for a "
            "consistent comparison.",
        ],
        "data": "synthetic: three temperatures and illustrative threshold",
        "rationale": "The alarm reveals the risk of treating a physical baseline as an error.",
        "talk": [
            "Would you compare the centred numbers with 25?",
            "No. The mean of 24 °C is meaningful. Keep the original scale or transform the threshold "
            "to 1 °C above the mean.",
            "A known drift is a different problem.",
        ],
        "plan_refs": ["4.5.4","4.5.5","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "drift",
        "topic": 4,
        "kind": "signal",
        "concept": "baseline",
        "stage": "Explore",
        "format": "H",
        "minutes": 1,
        "headline": "A drifting sensor can exaggerate the daily temperature change.",
        "text": ["Simulation"],
        "labels": ["Time (h)","Temperature (°C)","Reference","Sensor"],
        "visual": (
            "Room plot from 0 to 24 h and 20 to 30 °C. Grey reference B and blue readings with a "
            "rising error."
        ),
        "animation": [
            "Draw the grey daily cycle from midnight to midnight, passing through the noon peak "
            "before cooling again.",
            "Trace the blue readings with a growing separation.",
            "Draw an amber 1.2 °C bracket at noon and a 2.0 °C bracket at 20 h.",
        ],
        "data": "synthetic: B indices 0–143 add 0.1 °C/h from midnight",
        "rationale": "The daily cycle shows why a trend in the measured signal alone cannot identify drift.",
        "talk": [
            "Follow the gap between the two traces.",
            "The room warms and cools. The instrument error grows by 0.1 °C each hour.",
            "Here a matched reference gives us the error. Without it the daily cycle could confuse "
            "the fit.",
            "Subtract the error at each time.",
        ],
        "plan_refs": ["4.2.5","4.5.2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "detrend",
        "topic": 4,
        "kind": "before_after",
        "concept": "baseline",
        "stage": "Apply",
        "format": "V",
        "minutes": 1.5,
        "headline": "Detrending removes a justified time-dependent error.",
        "text": ["Simulation","Noon: 28.15 − 1.20 = 26.95 °C"],
        "labels": ["Time (h)","Temperature (°C)","Raw","Corrected"],
        "visual": "Two 0–24 h plots from 20 to 30 °C. A grey reference lies behind the lower blue readings.",
        "animation": [
            "Show the drifting record on top and below with both traces starting at midnight. Park "
            "the cursor over the first lower sample.",
            "Sweep a cursor across the lower plot subtracting 0.1 °C per hour since midnight.",
            "Pause at noon with the 1.20 °C subtraction marked.",
            "Finish at 23:50 and show the restored daily swing.",
        ],
        "data": "synthetic: B add then subtract 0.1 °C/h, indices 0–143",
        "rationale": "The same axes show the removed slope and the preserved physical cycle.",
        "talk": [
            "At noon twelve hours have passed.",
            "Subtract twelve times 0.1 from 28.15. That gives 26.95 °C.",
            "The corrected curve retains the room cycle. A blind trend fit could remove real warming.",
            "What if the error bends?",
        ],
        "plan_refs": ["4.5.5","4.5.2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "curvature",
        "topic": 4,
        "kind": "limits",
        "concept": "baseline",
        "stage": "Evaluate",
        "format": "S",
        "minutes": 1,
        "headline": "A straight correction can leave a curved error.",
        "text": ["Example"],
        "labels": ["Hours","Error (°C)","Linear estimate","Actual error"],
        "visual": "A calibration plot of error from 0 to 4 °C against 0–20 h, with three reference checks.",
        "animation": [
            "Place reference checks at (0,0) and (20,4) on the error plot. Leave the calibration "
            "point at 10 h hidden.",
            "Draw a straight chord and mark 2 °C at 10 h.",
            "Reveal the middle check at 1 °C and bend the curve through all three points.",
            "Mark the remaining −1 °C error after straight subtraction.",
        ],
        "data": "synthetic: illustrative quadratic error 0.01t² with t in hours",
        "rationale": "A midpoint check demonstrates why endpoint agreement can hide nonlinear drift.",
        "talk": [
            "Predict the halfway error.",
            "The line predicts 2 °C. The measured error is 1 °C, so the straight correction subtracts "
            "one degree too much.",
            "A curved model needs more reference checks to establish its shape.",
            "Real sensors can drift over years.",
        ],
        "plan_refs": ["4.5.2","4.5.5"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "chemical-drift",
        "topic": 4,
        "kind": "apply",
        "concept": "baseline",
        "stage": "Evaluate",
        "format": "G",
        "minutes": 1,
        "headline": "Drift compensation can help chemical recognition.",
        "text": ["Three years of drift data","Lowest average error across models"],
        "labels": ["Test sets","One second-place result"],
        "visual": "A chemical sensor beside three test-set tiles with a separate average badge.",
        "animation": [
            "Show the sensor and a three-year calendar strip above the empty test tiles. Highlight "
            "the first and last year to indicate the collection period.",
            "Uncover the three test tiles and mark one with a second-place ribbon.",
            "Reveal the average badge above the group.",
        ],
        "data": "E8",
        "rationale": (
            "The distinction between average performance and a single test matters when deploying a "
            "correction."
        ),
        "talk": [
            "Imagine an electronic nose identifying chemicals.",
            "Drift can reduce recognition accuracy. The study used data collected over three years.",
            "The proposed method had the lowest average error but ranked second on one test set.",
            "Ask how the correction behaves where you intend to use it.",
        ],
        "plan_refs": ["4.5.2","4.7.4"],
        "evidence": ["E8"],
        "controls": "",
    },
]

topic_5 = [
    {
        "id": "scaling",
        "topic": 5,
        "kind": "outline",
        "concept": "",
        "stage": "Understand",
        "format": "G",
        "minutes": 0.5,
        "headline": "Scale and decide",
        "text": ["Choose a scale for the decision. Save the original readings and the scale settings."],
        "labels": [],
        "visual": "Blue panel with all five cards at full strength and a dial in the final card.",
        "animation": ["Show all five cards.","Turn the final dial between its two marked scales."],
        "data": "illustration",
        "rationale": "The final card links scale choice to the earlier checks.",
        "talk": [
            "The readings are ready to compare.",
            "Which units serve the task?",
            "Watch how one quantity gets two numbers.",
        ],
        "plan_refs": ["4.6","4.7"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "rulers",
        "topic": 5,
        "kind": "analogy",
        "concept": "scale",
        "stage": "Understand",
        "format": "M",
        "minutes": 1,
        "headline": "Two rulers can give different numbers for one length.",
        "text": [],
        "labels": ["Metres","Centimetres"],
        "visual": "A blue rod exactly one metre long between a metre ruler above and a centimetre ruler below.",
        "animation": [
            "Show the blue rod aligned with zero on the upper ruler. Position the centimetre ruler "
            "below it with its zero displaced to the right.",
            "Slide the lower ruler up to the same starting edge.",
            "Drop a guide through the far end at 1 and 100.",
        ],
        "data": "illustration",
        "rationale": (
            "The rod is the physical quantity, the two rulers are unit scales and the common endpoint "
            "is the same measurement."
        ),
        "talk": [
            "Which ruler gives the larger number?",
            "Both describe one length. The numerical value depends on the unit.",
            "A normalised signal can also depend on the other samples. The ruler analogy ends there.",
            "Try the same idea on acceleration.",
        ],
        "plan_refs": ["4.6.3","4.6.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "unit-change",
        "topic": 5,
        "kind": "signal",
        "concept": "scale",
        "stage": "Explore",
        "format": "H",
        "minutes": 1.5,
        "headline": "Changing units multiplies every acceleration by 100.",
        "text": ["Simulation","1 m/s² = 100 cm/s²"],
        "labels": ["Time (ms)","Acceleration"],
        "visual": (
            "A 0–40 ms motor plot with a vertical scale changing from ±1.2 m/s² to ±120 cm/s². Keep "
            "sample positions fixed."
        ),
        "animation": [
            "Show the first cycle and a cursor at 10 ms.",
            "Switch the tick labels to centimetres per second squared while the dots stay fixed.",
            "Move the cursor to 30 ms and show the negative value in both units.",
        ],
        "data": "synthetic: A indices 0–20 multiplied by 100",
        "rationale": (
            "A stationary trace shows that a unit conversion changes numbers while preserving "
            "physical amplitude."
        ),
        "talk": [
            "Read the 10 ms value as 0.935 m/s² or 93.49 cm/s² using the full reading.",
            "At 30 ms the values are about −1.043 and −104.30 in the respective units.",
            "The time axis stays fixed. A zero reading stays zero.",
            "Now choose a dimensionless scale.",
        ],
        "plan_refs": ["4.6.3","4.6.4"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "range-map",
        "topic": 5,
        "kind": "method",
        "concept": "scale",
        "stage": "Apply",
        "format": "S",
        "minutes": 2,
        "headline": "Min-max scaling maps the observed range to zero through one.",
        "text": ["Example","(x − min) / (max − min)","(2 − 0) / (4 − 0) = 0.5"],
        "labels": ["Input","Output"],
        "visual": "Two aligned rulers spanning 0–4 and 0–1 with an amber input marker at 2.",
        "animation": [
            "Show the input ruler with endpoints 0 and 4. Place the amber marker at 2 and leave the "
            "output ruler blank underneath.",
            "Bracket the distance from 0 to 2.",
            "Draw the full span of 4 under that bracket and form the fraction.",
            "Transfer the midpoint to 0.5 on the output ruler.",
        ],
        "data": "synthetic: teaching range 0 to 4",
        "rationale": "The midpoint explains the denominator as a span before students face an irregular range.",
        "talk": [
            "How far along the observed range is two?",
            "Subtract the minimum, then divide by the range. Two divided by four gives one half.",
            "A constant record has zero range. Standard min-max scaling is then undefined.",
            "Watch what happens to physical zero on the motor.",
        ],
        "plan_refs": ["4.6.1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "normalised-motor",
        "topic": 5,
        "kind": "before_after",
        "concept": "scale",
        "stage": "Explore",
        "format": "V",
        "minutes": 2,
        "headline": "The scaled motor trace has a new zero.",
        "text": ["Simulation"],
        "labels": ["Time (ms)","Acceleration (m/s²)","Scaled value"],
        "visual": (
            "Stack two 0–200 ms plots with aligned ticks. Upper scale −1.2 to 1.2 m/s², lower −0.1 to "
            "1.1. show the same blue samples."
        ),
        "animation": [
            "Draw the raw trace and mark its minimum and maximum with short horizontal ticks. Leave "
            "the lower plot empty for the scaled values.",
            "Map the lowest and highest samples to 0 and 1 below.",
            "Fill in the other samples at their scaled heights.",
            "Connect physical zero to a dashed line at about 0.508 below.",
        ],
        "data": "synthetic: A indices 0–100 scaled by their own minimum and maximum",
        "rationale": "The paired traces expose the loss of a directly readable physical zero.",
        "talk": [
            "The observed extremes are −1.072 and 1.040 m/s².",
            "The lowest sample becomes zero. Zero acceleration maps to about 0.508. The lower plot "
            "uses a different vertical scale because the units changed.",
            "The time pattern stays. To recover amplitudes save both endpoints.",
            "A different scale uses typical spread.",
        ],
        "plan_refs": ["4.6.1","4.6.3","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "standardise",
        "topic": 5,
        "kind": "method",
        "concept": "scale",
        "stage": "Apply",
        "format": "S",
        "minutes": 1.5,
        "headline": "Standardisation measures distance in standard deviations.",
        "text": ["Example","z = (x − mean) / SD","(6 − 4) / 2 = 1"],
        "labels": ["Mean 4","Value 6"],
        "visual": "A ruler from 0 to 8 with a blue centre tick at 4 and a movable amber marker at 6.",
        "animation": [
            "Show the mean and the value on the upper ruler. Place a blue tick at 4 and an amber dot "
            "two units to its right.",
            "Draw a two-unit arrow from 4 to 6.",
            "Lay one SD bracket of length 2 over the arrow.",
            "Replace the ruler by a −2 to 2 score scale with the marker at +1.",
        ],
        "data": "synthetic: reference mean 4 and SD 2",
        "rationale": "The familiar z-score now serves as a coordinate rather than a flag.",
        "talk": [
            "How far from the mean is six?",
            "It is two units above four. With SD two that is one standard deviation.",
            "The result has no physical unit. A zero SD makes the division undefined.",
            "A new observation may lie far outside the fitted range.",
        ],
        "plan_refs": ["4.6.2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "new-peak",
        "topic": 5,
        "kind": "limits",
        "concept": "scale",
        "stage": "Evaluate",
        "format": "H",
        "minutes": 2,
        "headline": "A new peak can exceed the fitted range.",
        "text": ["Example","Training range 0 to 4"],
        "labels": ["New value 6","Scaled value 1.5"],
        "visual": (
            "An input ruler from 0 to 8 linked to an output ruler from 0 to 2. Shade the fitted "
            "intervals."
        ),
        "animation": [
            "Show the shaded training span and its image from zero to one.",
            "Move the input marker from 4 to 6 and the output from 1 to 1.5.",
            "Show a second hollow marker clamped at 1 and bracket the lost half unit.",
        ],
        "data": "synthetic: fixed endpoints 0 and 4, new value 6",
        "rationale": "The moving marker distinguishes scaling from a separate clipping operation.",
        "talk": [
            "Keep the original endpoints and divide six by four.",
            "The result is 1.5. Forcing it to one would hide the excess.",
            "Fit the scale on training data and retain it for new cases.",
            "Choose an appropriate scale for an alarm.",
        ],
        "plan_refs": ["4.6.5","4.6.1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "scale-choice",
        "topic": 5,
        "kind": "check",
        "concept": "scale",
        "stage": "Evaluate",
        "format": "L",
        "minutes": 2.5,
        "headline": "Which scale would you use for a fixed vibration alarm?",
        "text": ["Example","Alarm at 1 m/s²"],
        "labels": ["Physical units","Separate min-max scales"],
        "visual": "Two motor cards with peak values 0.8 and 1.2 m/s² and a shared alarm line.",
        "animation": [
            "Show the two peaks at 0.8 and 1.2 m/s² on the two motor cards. Ask students to choose a "
            "scale before showing the alarm result.",
            "Mark the second peak above the shared alarm line.",
            "Convert both peaks to 1 on separate min-max rulers and hide the physical labels.",
            "Restore the labels and the original alarm line.",
        ],
        "data": "synthetic: two records with minima zero and maxima 0.8 and 1.2 m/s²",
        "rationale": "The two motors reveal why independent scaling can hide differences between machines.",
        "talk": [
            "Choose physical units for this alarm.",
            "Only the second motor crosses the threshold. Separate scaling makes both maxima one.",
            "A shared scale with a consistently converted threshold could work too.",
            "Use the same reasoning when preparing inputs for a model.",
        ],
        "plan_refs": ["4.6.5","4.7.4","LO2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "wearable-test",
        "topic": 5,
        "kind": "apply",
        "concept": "scale",
        "stage": "Apply",
        "format": "V",
        "minutes": 3,
        "headline": "A wearable model needs a fair test of missing inputs.",
        "text": ["Example","Compare complete and masked trials."],
        "labels": ["Complete","One stream hidden","Estimated"],
        "visual": (
            "Two linked wearable input panels with three symbolic channels feeding the same "
            "classifier and a shared answer card."
        ),
        "animation": [
            "Show a complete trial and its known class on the left, with the three input paths "
            "intact.",
            "Copy it to the right and cover the middle stream.",
            "Insert a hollow estimate into the hidden channel and pass both trials through the same "
            "model.",
            "Align the two outputs with the known class for scoring.",
        ],
        "data": "E1 and E6. Illustrative test design, no study scores shown.",
        "rationale": "The paired trial turns the AI objection into a practical evaluation exercise.",
        "talk": [
            "How could we test the cost of a missing stream?",
            "Keep complete trials aside. Hide one stream, estimate it and compare classification "
            "accuracy with the complete trials.",
            "E1 concerns wearable classification. E6 used masking on wind-farm data. This exercise "
            "combines those ideas.",
            "Repeat across several types of missingness before deployment.",
        ],
        "plan_refs": ["4.7.3","4.3.5","LO3"],
        "evidence": ["E1","E6"],
        "controls": "",
    },
    {
        "id": "wind-inputs",
        "topic": 5,
        "kind": "apply",
        "concept": "scale",
        "stage": "Apply",
        "format": "G",
        "minutes": 2,
        "headline": "A wind-farm study scaled fifteen inputs per turbine.",
        "text": ["Normalise the inputs and test hidden values."],
        "labels": ["Turbine","Inputs","Mask"],
        "visual": "One turbine beside a compact stack of fifteen input strips and a separate test tray.",
        "animation": [
            "Show the turbine and count the fifteen strips as one stack beside it. Keep the test tray "
            "empty.",
            "Align the strip lengths to represent normalisation without specifying a formula.",
            "Move a copy to the test tray and cover one cell with an opaque square.",
            "Lift the square to show the retained answer for comparison.",
        ],
        "data": "E6. Schematic strips and mask",
        "rationale": "The study gives a concrete use for consistent scaling and deliberate masking.",
        "talk": [
            "Why would a model receive many scales?",
            "The study normalised fifteen characteristics per turbine and tested artificially masked "
            "complete data as well as inherently missing data.",
            "Artificial gaps give a known answer. Real gaps may follow different patterns.",
            "Look at a correction that still leaves bias.",
        ],
        "plan_refs": ["4.6.5","4.7.4"],
        "evidence": ["E6"],
        "controls": "",
    },
    {
        "id": "air-monitor",
        "topic": 5,
        "kind": "limits",
        "concept": "scale",
        "stage": "Evaluate",
        "format": "V",
        "minutes": 3,
        "headline": "Corrected air readings can still underestimate pollution.",
        "text": ["Cook County, Illinois","PM₂.₅ roughly 30% low"],
        "labels": ["Reference","Corrected"],
        "visual": (
            "Two vertical bars indexed to a reference of 100 on a 0–110 relative scale. Use a hatched "
            "upper gap."
        ),
        "animation": [
            "Show the reference bar at 100 on the left of the common scale. Leave the corrected bar "
            "empty and place a dashed guide at the reference height.",
            "Raise the corrected bar to about 70.",
            "Bracket the remaining gap of about 30 and reveal the county label.",
        ],
        "data": "E2. Relative index illustrates the reported local estimate",
        "rationale": (
            "The local study challenges the assumption that a correction guarantees accurate "
            "environmental decisions."
        ),
        "talk": [
            "What would a low estimate do to an air-quality alert?",
            "The Cook County analysis found corrected PurpleAir data roughly 30% low by a fitted "
            "linear model.",
            "The 100 and 70 bars illustrate a relative comparison. They are not measured "
            "concentrations.",
            "Check against a local reference before relying on the alert.",
        ],
        "plan_refs": ["4.7.1","4.1.3"],
        "evidence": ["E2"],
        "controls": "",
    },
    {
        "id": "solar-loss",
        "topic": 5,
        "kind": "limits",
        "concept": "scale",
        "stage": "Evaluate",
        "format": "C",
        "minutes": 2,
        "headline": "Heavy cleaning can leave an unrepresentative record.",
        "text": ["Very poor solar data"],
        "labels": ["Original","Retained"],
        "visual": "A schematic solar log with six time slots, four bearing warning marks and two clear slots.",
        "animation": [
            "Show all six slots with warning marks on the middle four. Place an empty review tray "
            "below the log.",
            "Move the four suspect slots to a separate review tray.",
            "Bracket the two remaining endpoints and expose the missing middle period.",
        ],
        "data": "E7. Illustrative six-slot record",
        "rationale": (
            "The missing period makes the cost of aggressive screening visible before the class "
            "activity."
        ),
        "talk": [
            "What can two surviving readings tell us about a day?",
            "For very poor photovoltaic data, IEA PVPS guidance warns that cleaning can remove too "
            "much information.",
            "The six slots illustrate that risk. The retained endpoints could miss daytime "
            "production.",
            "Record coverage and suspend a summary when the evidence is too thin.",
        ],
        "plan_refs": ["4.7.4","4.1.3"],
        "evidence": ["E7"],
        "controls": "",
    },
    {
        "id": "monitor-design",
        "topic": 5,
        "kind": "innovate",
        "concept": "scale",
        "stage": "Innovate",
        "format": "S",
        "minutes": 3,
        "headline": "A monitoring system can route doubtful readings for review.",
        "text": ["Example"],
        "labels": ["Sensor","Raw record","Quality check","Estimate","Alert","Review"],
        "visual": (
            "A vertical signal path with a raw archive branch and two output routes. Use solid arrows "
            "for observations and dashed arrows for estimates."
        ),
        "animation": [
            "Send a blue sample from the sensor into the archive and quality check.",
            "Route a valid high reading to the alert path.",
            "Send a missing reading to the estimate box and attach a hollow flag.",
            "Divert the estimated peak to review with a link back to the archive.",
        ],
        "data": "illustration",
        "rationale": (
            "A branching design gives students a way to preserve evidence while automating routine "
            "decisions."
        ),
        "talk": [
            "Design a room monitor with a partner.",
            "Save raw time and value before changing anything. Check range, timing and calibration "
            "status.",
            "A high valid reading can trigger an alert. An uncertain estimate near the threshold "
            "should prompt review.",
            "How would you justify those choices on a damaged record?",
        ],
        "plan_refs": ["4.7.1","4.7.4","LO2"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "compare-repairs",
        "topic": 5,
        "kind": "apply",
        "concept": "scale",
        "stage": "Evaluate",
        "format": "V",
        "minutes": 2,
        "headline": "Two repairs can give different estimates at the same time.",
        "text": ["Simulation","Motor at 24 ms"],
        "labels": ["Local median","Straight line","Withheld value"],
        "visual": (
            "Two 16–32 ms plots on −1.5 to 3.5 m/s² axes show the same nine motor samples with hollow "
            "centre markers and a grey cross at the withheld reading."
        ),
        "animation": [
            "Show the original spike at 24 ms on both traces with a solid amber triangle at 3 m/s².",
            "Move the upper centre to the local median of −0.270.",
            "Join the 22 and 26 ms samples below and move the lower centre to −0.511.",
            "Show the grey cross at −0.584 on both plots and bracket each error.",
        ],
        "data": "synthetic: A indices 8–16, index 12 set to 3 then repaired by median or interpolation",
        "rationale": (
            "The direct comparison asks students to decide whether a robust centre or a local slope "
            "better serves the motor task."
        ),
        "talk": [
            "Which repair tracks the falling wave more closely?",
            "Average the neighbours −0.270 and −0.753 to get about −0.511 m/s² using full precision.",
            "The straight line misses by about 0.073, compared with 0.314 for the median.",
            "Here the neighbours are reliable. A second nearby spike could change that choice.",
            "Apply the same reasoning in pairs.",
        ],
        "plan_refs": ["4.4.4","4.3.3","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "record-lab",
        "topic": 5,
        "kind": "activity",
        "concept": "scale",
        "stage": "Apply",
        "format": "L",
        "minutes": 10,
        "headline": "Investigate the room record and defend each repair.",
        "text": ["Simulation","Keep original and corrected vibration segments for Part 5."],
        "labels": ["Room (°C)","Time (h)","Motor (m/s²)","Time (ms)"],
        "visual": (
            "Show B at 0–24 h and 15–45 °C above A at 0–40 ms and −1.5 to 3.5 m/s². Provide matching "
            "printed traces, reference checks and two motor strips. Provide the damaged and corrected "
            "motor strips with the 24 ms sample marked for comparison."
        ),
        "animation": [
            "Start with the damaged records and let pairs mark suspect positions for two minutes.",
            "Reveal the room reference checks at 0, 16 and 20 h. Give pairs three minutes to identify "
            "offset and drift.",
            "Expose the invalid-value code and the motor fault note. Allow three minutes to choose "
            "repairs and mark estimates.",
            "Use the final two minutes to compare the motor strips and retain both for Part 5.",
        ],
        "data": (
            "synthetic: B add 1 °C plus 0.1 °C/h throughout, remove indices 49–95, set index 108 to "
            "invalid 40 °C. A indices 0–20 set index 12 to 3 m/s²"
        ),
        "rationale": (
            "The activity integrates fault identification, justified correction and evidence "
            "preservation in one practical decision."
        ),
        "talk": [
            "Work in pairs. Mark the gap, unrealistic reading, offset and drift before proposing "
            "changes.",
            "Reference checks at 0, 16 and 20 h give 21.00, 25.37 and 22.51 °C respectively. Compare "
            "the logger values of 22.00, 27.97 and 25.51 °C.",
            "The errors are 1, 2.6 and 3 °C. Subtract 1 °C plus 0.1 °C per hour. Keep the long gap "
            "visible and mark the invalid 40 °C code as missing.",
            "The motor note confirms an injected spike. Replace it with the nine-point median and "
            "mark the change.",
            "Keep the original and corrected vibration segments for Part 5, where you will compare "
            "RMS, kurtosis and crest factor.",
        ],
        "plan_refs": ["ACT","LO1","LO2","LO3","4.7.1"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "review-repairs",
        "topic": 5,
        "kind": "check",
        "concept": "scale",
        "stage": "Evaluate",
        "format": "H",
        "minutes": 4,
        "headline": "Which room readings can you defend after correction?",
        "text": ["Simulation"],
        "labels": ["Reference","Corrected","Unknown"],
        "visual": "A 0–24 h room plot from 20 to 30 °C with a blank interval and a separate invalid slot.",
        "animation": [
            "Show the corrected trace with the noon interval hidden. Leave a break between the 8 h "
            "and 16 h endpoints.",
            "Reveal reference checks and mark agreement at midnight and 16 h.",
            "Outline the missing interval and the invalid slot with separate dashed brackets.",
            "Ask pairs to defend one retained value and one unknown.",
        ],
        "data": "synthetic: B offset +1 °C and drift +0.1 °C/h, indices 49–95 absent, index 108 invalid",
        "rationale": (
            "The debrief distinguishes calibration evidence from an estimate over an unobserved "
            "interval."
        ),
        "talk": [
            "Which values have independent support?",
            "The reference checks support removing the estimated offset and drift. They do not supply "
            "the missing stream.",
            "Leave the long gap and invalid slot marked. A short interpolation at the invalid slot "
            "could suit a low-risk display.",
            "Explain the effect on a peak alarm.",
        ],
        "plan_refs": ["LO1","LO2","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "assessment",
        "topic": 5,
        "kind": "check",
        "concept": "scale",
        "stage": "Evaluate",
        "format": "P",
        "minutes": 3,
        "headline": "Can you defend a repair in three sentences?",
        "text": ["Name the fault.","Choose an action.","Explain what the decision could lose."],
        "labels": ["Example","Impact at 24 ms"],
        "visual": (
            "An assessment card with an impact log beside a nine-dot motor strip at 16–32 ms and −1.5 "
            "to 3.5 m/s²."
        ),
        "animation": [
            "Show the motor strip and log together. Keep the prompts hidden and leave space for the "
            "three written responses below.",
            "Reveal the three prompts one at a time as students write.",
            "Underline the aligned event and sample times after answers are collected.",
        ],
        "data": "synthetic: A index 12 set to 3 m/s² with hypothetical impact log",
        "rationale": "An individual response tests all three outcomes after the paired exercise.",
        "talk": [
            "Write your answer independently.",
            "A strong answer identifies a spike and keeps it flagged because the log supports an "
            "impact.",
            "Replacing it might hide a genuine event from automated monitoring.",
            "Give credit for a justified investigation plan that preserves the original.",
        ],
        "plan_refs": ["LO1","LO2","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "recap-route",
        "topic": 5,
        "kind": "recap",
        "concept": "",
        "stage": "Evaluate",
        "format": "G",
        "minutes": 2,
        "headline": "A repair changes the evidence behind a decision.",
        "text": ["Inspect the record.","Justify the change.","Compare the result."],
        "labels": ["Raw","Corrected"],
        "visual": "Two small motor strips at 0–40 ms and −1.5 to 3.5 m/s² above three action cards.",
        "animation": [
            "Show the original spike at 24 ms and the inspection card beside it. Keep the second "
            "motor strip hidden.",
            "Reveal the confirmed fault note beside the second card.",
            "Place the corrected trace below and join the two centre samples with a dashed line.",
        ],
        "data": "synthetic: A index 12 set to 3 then replaced by −0.270 m/s²",
        "rationale": "The recap reconnects the numerical repair to its justification.",
        "talk": [
            "Return to the motor you saw at the start.",
            "A flag tells you where to investigate. A reference or a fault note supports a change.",
            "Compare the two records and keep the reason for each edit.",
            "The next part will use both versions.",
        ],
        "plan_refs": ["LO1","LO2","LO3"],
        "evidence": [],
        "controls": "",
    },
    {
        "id": "handover",
        "topic": 5,
        "kind": "close",
        "concept": "",
        "stage": "Evaluate",
        "format": "I",
        "minutes": 1,
        "headline": "One changed sample can alter the next analysis.",
        "text": [],
        "labels": ["Original","Corrected"],
        "visual": (
            "A technician holds the two motor strips side by side with the 24 ms sample circled on "
            "both. Use 0–40 ms and −1.5 to 3.5 m/s²."
        ),
        "animation": [
            "Show the technician holding the original strip on the left, with the 24 ms spike circled "
            "in amber.",
            "Slide the corrected strip alongside it and link the two circled positions.",
            "Hold both strips while students predict the effect of the single change.",
        ],
        "data": "synthetic: A indices 0–20, index 12 set to 3 then repaired by local median",
        "rationale": "The open prediction gives the retained records a purpose in the next lesson.",
        "talk": [
            "Take both strips with you.",
            "One peak changed while the other twenty values stayed fixed.",
            "Predict which measure of vibration will respond most to the change. We will test that "
            "prediction in Part 5.",
        ],
        "plan_refs": ["ACT","LO3"],
        "evidence": [],
        "controls": "",
    },
]

board = {
    "part": "part4_signal_preprocessing",
    "title": "Signal Preprocessing and Data Quality",
    "relevance": {
        "verdict": "Relevant",
        "why": "Measurement errors and gaps affect decisions in flight systems and wearable health tasks.",
        "against": (
            "Correction can leave bias, hide genuine events or remove too much information. "
            "AI can fill some gaps well, with results that depend on the signal and the task."
        ),
    },
    "topics": [
        {"n": 1, "name": "Assess signal quality", "covers": ["4.1", "4.2"],
         "take_home": ["Compare repeated readings with a reference. Look for damage before choosing a repair."]},
        {"n": 2, "name": "Find and fill gaps", "covers": ["4.3"],
         "take_home": ["Mark missing times and keep estimates visible."]},
        {"n": 3, "name": "Investigate outliers", "covers": ["4.4"],
         "take_home": ["Flag unusual values. Check the cause before replacing a reading."]},
        {"n": 4, "name": "Correct the baseline", "covers": ["4.5"],
         "take_home": ["Use a reference to justify what you subtract. Protect real changes."]},
        {"n": 5, "name": "Scale and decide", "covers": ["4.6", "4.7"],
         "take_home": ["Choose a scale for the decision. Save the original readings and the scale settings."]},
    ],
    "slides": topic_0 + topic_1 + topic_2 + topic_3 + topic_4 + topic_5,
    "plan_changes": [
        {
            "type": "merge",
            "item": "4.5.3, 4.5.6",
            "current": "Baseline subtraction. Sensor offset correction.",
            "proposed": "Teach offset calibration and subtraction in one worked motor example.",
            "reason": "With 49 plan items in 110 minutes, a shared example leaves time for the drift comparison.",
            "evidence": [],
        },
        {
            "type": "move",
            "item": "4.7.2",
            "current": "Correcting inaccurate robotic sensor measurements.",
            "proposed": "Introduce the robotic stop during offset calibration in 4.5.",
            "reason": "The known stop supplies a reference before students decide what to subtract.",
            "evidence": [],
        },
        {
            "type": "add",
            "item": "ACT",
            "current": "Retain an original and a corrected motor vibration segment for Part 5.",
            "proposed": "Retain the repair flag and method with both segments.",
            "reason": "Part 5 needs the repair history to interpret changes in peak-sensitive statistics.",
            "evidence": [],
        },
    ],
}
assert sum(row["minutes"] for row in board["slides"]) == 110
(root / "draft.json").write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n", encoding="utf8")

