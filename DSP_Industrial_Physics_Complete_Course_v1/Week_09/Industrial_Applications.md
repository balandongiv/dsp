# B. Industrial Physics relevance
The industrial physicist decides which measured bandwidth serves a physical question, verifies acquisition/calibration and communicates retained/lost information to engineers. FIR offers a transparent finite response and predictable retained-band delay, at the cost of computation and latency. It cannot separate wanted and unwanted components occupying the same band or repair acquisition aliasing.

| Classification / role | Physical problem, measurement and sensor | Technique and information | Collaboration, decision and limitations |
|---|---|---|---|
|**Primary measured research case:** Paderborn healthy-bearing test rig|Vibration channel vibration_1 from an instrumented electromechanical drive; nominal64kHz; native amplitude calibration unverified.|Causal101tap lowpass under explicitly educational0–2kHz retention/5kHz rejection specification; see retained waveform and delay.|With mechanical/instrumentation engineers, test a bandwidth-limited monitoring path; producer metadata/reference measurements needed to determine whether higher frequencies contain diagnostic information. No fault is removed or proven.|
|Proposed educational industrial scenario: force measurement|Slow force with high-frequency electrical pickup; load cell conditioner/DAQ in N after calibration.|Lowpass matching the required force dynamics; known delay entered in timing budget.|With process/control engineers, accept only if useful dynamics and response time survive. Pickup and force may overlap; absent a reference, noise reduction is unproven.|
|Proposed educational industrial scenario: PV DC bus|Voltage transients and switching components; isolated rated voltage probe and DAQ, V.|FIR preserves the specified low-frequency voltage band while attenuating intentionally excluded switching region.|With power/solar engineers, choose the analysis channel bandwidth; filtering may conceal switching events that another investigation needs. No power claim from voltage alone.|
|Proposed educational industrial scenario: acoustic measurement|Band-limited inspection channel; calibrated microphone gives Pa, otherwise relative amplitude.|Linear-phase FIR protects relative retained-band timing under a stated band specification.|With electroacoustic engineers, compare events at known delay. Digital rejection cannot replace analogue anti-aliasing or microphone calibration.|

Only the first row is an authenticated measured research dataset; the other rows are physics-based teaching scenarios, not citations of factory deployment. SciPy documentation supports software behaviour, not industrial-adoption claims.

## C. Elective relationships (conditional on actual outlines)
| Subject | Strength / category | Existing knowledge if taught | DSP addition and integration | Boundary |
|---|---|---|---|---|
|Noise and Vibration|Direct, complement|Resonance and acceleration measurement|Specify which vibration band serves the question, check FIR response/delay|No mechanical-response derivation; do not discard resonance evidence by assumption.|
|Microcontrollers|Direct, complement/possible overlap|Sampled acquisition and processor limits|Taps, memory and causal delay before a hardware implementation|No microcontroller code; arithmetic estimate not a benchmark.|
|Electroacoustics|Direct, complement/possible overlap|Microphone/transducer bandwidth|Define a linear-phase inspection band and timing budget|Coordinate filter vocabulary; no duplicate transducer theory.|
|Solar Technology Systems|Supporting, complement|PV/inverter components and operating conditions|Choose analysis-band rejection of excluded switching content|No converter topology or fault diagnosis.|
|Communication Electronics|Supporting, possible overlap|Baseband and unwanted adjacent components|Finite impulse response, magnitude/phase and practical specification|No modulation or receiver design; programme team coordinates repeated filter basics.|
|Renewable Energy|Supporting, complement|Slow and fast system phenomena|Explain the analysis bandwidth appropriate to energy-system dynamics|No general energy-system modelling or slow-record forecast.|

No elective is assumed a universal prerequisite or earlier in sequence. At least Noise and Vibration plus Microcontrollers provide substantial complementary links.
