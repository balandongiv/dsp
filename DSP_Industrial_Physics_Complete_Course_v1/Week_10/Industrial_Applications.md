# B. Physics and industrial relevance
A physicist working with instrumentation and mechanical engineers can translate useful physical bandwidth and timing into an explicit processing requirement, then check whether output remains interpretable. IIR filtering offers a compact response but adds frequency-dependent phase and state initialization issues. Lower arithmetic/state requirements may benefit an embedded implementation; actual speed, power and latency must be benchmarked on target hardware rather than inferred from order alone.

The filtering principles and SOS implementation are documented in [SciPy's signal-processing tutorial](https://docs.scipy.org/doc/scipy/tutorial/signal.html). The applications below are proposed engineering teaching scenarios, not independently verified plant deployments. Paderborn data are authentic research test-rig measurements; the imposed lowpass does not describe the original acquisition response or establish a fault.

| Example / evidence status | Problem, quantity and sensor | DSP result and decision | Limitations / collaboration |
|---|---|---|---|
| **Primary: bearing measurement-band processing; proposed educational requirement on measured research data** | Housing vibration recorded by test-rig accelerometer; supplied values remain native amplitude, calibration unverified. Engineers propose retaining ≤2 kHz and suppressing ≥5 kHz. | Butterworth SOS meeting the same W9 specification; compare magnitude, causal timing and event reshaping against the provided FIR. Physicist justifies the measurement band and waveform limitations. | Mechanical/instrumentation engineer must supply actual fault frequencies, mounting, calibration and operating context. Useful impacts may lie outside the proposed passband; the chosen band is a teaching specification, not a proven diagnostic optimum. |
| Acoustic instrumentation, proposed scenario; optional | Microphone voltage V or normalized digital amplitude when calibration absent; remove a known unwanted high-frequency region. | Compact causal lowpass can meet a bandwidth constraint for an event monitor. | Electroacoustic/electronics engineers need acoustic bandwidth, latency and calibration requirements. No Pa/dB SPL without calibration; group delay does not uniquely determine pulse onset. |
| Renewable-system voltage acquisition, proposed scenario; optional | Voltage transducer/ADC gives V; known measurement bandwidth needed before control display. | Select causal lowpass only after sampling and anti-alias requirements are set; compare state count and response time. | Energy/instrumentation engineer sets protection/control requirements. Digital filtering cannot undo aliasing or converter clipping. The 64 kHz vibration specification is not transferred blindly to PV data. |

Benefits: students make a constrained method choice rather than memorize families. Limitation: one stable lowpass cannot guarantee diagnostically preserved impact information. Preserve unfiltered measurements and inspect a reference event.

## C. Conditional elective mapping
Actual course outlines are unavailable; no elective is assumed completed. “Prerequisite-if-taught” means useful prior exposure, not a required enrolment condition.

| Elective | Strength / relationship | Possible prior knowledge | New DSP contribution / integration and boundary |
|---|---|---|---|
| Microcontrollers | Direct complement; hardware prerequisite-if-taught; possible recursion overlap | Sampling/buffering and embedded resource constraints | SOS states, causal timing and numeric robustness support firmware discussion. No hardware registers or embedded implementation lab; target deployment needs separate benchmark. |
| Noise and Vibration | Direct complement; possible response overlap | Mechanical bandwidth, impacts and sensors | Choose a band and evaluate whether IIR timing reshapes a vibration event. Do not reteach mechanical resonance or diagnose a bearing from filtered amplitude alone. |
| Electroacoustics | Direct complement; possible filter-response overlap | Microphone response/calibration | Causal phase tradeoff for a pulse waveform; no repeated acoustic transducer theory. |
| Communication Electronics | Supporting/direct if filters taught; coordination overlap | Circuit filters and frequency response | SOS numerical representation and time-domain consequences; avoid redoing analogue design or modulation. |
| Solar Technology Systems | Supporting complement | Voltage sensing and operational dynamics | Transfer a requirements-first workflow, not the vibration cutoff numbers; no PV component lesson. |
| Renewable Energy | Supporting complement | Measurement/control of generation systems | Distinguish causal monitoring from retrospective offline analysis; no new energy dataset compulsory. |

The primary investigation serves both Microcontrollers and Noise and Vibration strongly; other mappings remain optional contextual links.
