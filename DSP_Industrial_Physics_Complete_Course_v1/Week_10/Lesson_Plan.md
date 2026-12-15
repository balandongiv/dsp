# Week 10 — IIR digital filtering
B10 author v0.2; master v0.2, other five-document mapping baseline v0.1, AUTHOR_BRIEF v0.2. No course-boundary change. W9's requirements and FIR comparator are supplied by the coordinator.

## A. Overview and outcomes
One investigation: can a compact causal IIR satisfy the existing vibration measurement requirement while preserving acceptable timing? This week compares implementations against the same specification, rather than repeating FIR design.

Students will:
1. Select a Butterworth IIR order and SOS representation for a stated magnitude/timing requirement (CLO2).
2. Apply causal SOS filtering and verify magnitude response, pole locations and reference output using Python (CLO3).
3. Evaluate IIR timing, settling and numerical limitations against the supplied FIR solution (CLO4).

Prerequisites: W5 LTI/convolution, causal history and zero initial state; W6 spectrum/phase; W9 passband/stopband, response plots, FIR constant delay. No pole algebra or z-transform derivation assumed. Poles are introduced as supplied numerical stability indicators, with a one-sentence meaning before code. W11 investigates relative timing; frequency-dependent distortion here motivates its caution about waveform similarity.

Specification shared with W9: fs=64000 Hz; pass 0–2000 Hz, loss ≤1 dB; stop 5000 Hz–Nyquist, attenuation ≥40 dB; 2000–5000 Hz transition; causal processing with passband group-delay target ≤2 ms. The group-delay target alone is not a complete transient latency guarantee. Reference FIR: 101 taps, Hamming window, firwin cutoff 3500 Hz, constant delay 50/fs=0.78125 ms. IIR: one buttord/Butterworth SOS design. No other filter family or design method is compulsory.

A,D: this file. B,C: Industrial_Applications.md. E: Theory_and_Equations.md. F,G,I,J: Lecturer_Notes.md and notebooks. H: Assessment_and_Answers.md. Execution and review evidence: Review_Report.md.

## D. Exact 120-minute plan, including student execution
| Time | Lecturer action, theory and mathematics | Student action and output | Question, misconception and evidence |
|---|---|---|---|
| 0–15 (15) | Retrieve W9 specification and FIR magnitude/delay. Present the same measured bearing trace and ask whether implementation cost can fall without violating requirements. | Annotate pass/stop bands, state one timing risk and predict a tradeoff. | “Is lower order automatically better?” Misconception: order alone decides quality. Evidence: answer cites magnitude and timing together. |
| 15–40 (25) | Explain recursive feedback, biquad recurrence, poles as provided stability indicators, and SOS numerical representation. Contrast finite FIR response with a decaying but theoretically unbounded IIR tail. | Trace one recurrence output using supplied numbers; identify a feedback term and classify a pole magnitude. | “Does stable mean zero distortion?” Misconception: all stable filters preserve peaks. Evidence: students separate boundedness from phase. |
| 40–60 (20) | Interpret 20log10|H|, pass loss, stop attenuation and frequency-dependent group delay; translate SciPy parameters with fs explicitly. Distinguish Wn from pass edge. | Compute 40 dB amplitude ratio, check units, interpret provided response table and 2 ms timing target. | “Why is Wn about 2237 Hz rather than 2000?” Misconception: Butterworth cutoff is the pass edge. Evidence: student identifies the −3 dB cutoff convention. |
| 60–95 (35) | Guide 5 min data/units, 10 min design and assertions, 10 min causal reference/measured outputs, 10 min one stop-attenuation parameter change. Use prepared local subset. | Run scaffold; obtain order, Wn, stability radius, measured response, and one changed design result. Preserve raw data and native units. | “What does a passed response check fail to establish?” Misconception: design code alone verifies performance. Evidence: report measured grid response, edge check and finite-signal limit. |
| 95–115 (20) | Facilitate decision against supplied FIR with a known pulse and measured trace; discuss startup and optional offline caution verbally. | Write recommendation supported by loss, attenuation, delay and physical-event limitations. Complete one plot question and scenario. | “Can we shift the IIR by one number to undo all distortion?” Misconception: all frequency components share one delay. Evidence: decision states frequency dependence and retains raw trace. |
| 115–120 (5) | Exit prompts: SOS reason; causal/offline distinction; one missing diagnostic measurement. | Give short responses without library-name memorisation. | Evidence: distinguishes numerical representation, temporal requirements and physical inference. |
| **Total** | **120 minutes** | | |

No separate lab is assumed. Installations/downloads are prepared administratively, not counted as extra conceptual teaching. Optional offline example is a caution, not a second compulsory algorithm. Actual student timing remains to be piloted.

## Revised core/supplied delivery rule — J review
Pole extraction, phase unwrap/gradient and dense response assertions are supplied diagnostics. Students are not required to implement or trace these internals. Core output: a compliance table plus one phase/timing statement for the same specification; do not introduce a second IIR family.

Assessment banks are selectable/formative resources: use only prompts named in this timed plan. All seven questions are not additional compulsory in-class tasks.
