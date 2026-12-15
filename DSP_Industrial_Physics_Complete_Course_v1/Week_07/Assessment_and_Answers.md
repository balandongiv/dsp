# H. Formative assessment pool and marking
Seven questions,30marks. Select Q2/Q4/Q6 for class discussion; do not add all as an extra lab. Mark method justification and physical interpretation rather than API-name recall. Numerical stimuli are provided here and notebook plots are generated from the actual bundled recording. CLO1 is prerequisite reinforcement; primary W7 assessment targets2/3/4.

## Q1 Conceptual — CLO4,3marks
A whole-record PSD has a strong1kHz peak. Can it establish whether that component was present at2s or8s? Why use STFT?
Answer: no temporal attribution from one average(1); STFT restricts analysis to overlapping local windows(1); localisation is limited by window support rather than instantaneous certainty(1).

## Q2 Conceptual/parameter selection — CLO2,4marks
At16kHz, L256,H128. A colleague changes H64 and claims temporal resolution doubled. Evaluate with numbers.
Answer: Tw16ms unchanged(1), hop changes8→4ms(1), df62.5Hz unchanged with nfft256(1), denser dependent columns do not halve physical support/guarantee independent resolution(1).

## Q3 Conceptual/units — CLO4,3marks
The normalised audio spectrogram shows−40dB relative to1FS²/Hz. Does that mean−40dB SPL? Explain.
Answer: density1e−4FS²/Hz(1); reference is digital full-scale density, not acoustic pressure reference(1); pressure calibration/frequency response required for acoustic-level inference(1).

## Q4 Numerical results interpretation — CLO4,5marks
Two generated views use A:L256,H128; B:L2048,H1024 at16kHz. View B shows a short broadband episode over several adjacent columns. A student reports that the physical event lasted exactly128ms because the window did. Evaluate and select the better view for a20ms timing question.
Answer: TwA16ms,TwB128ms(1); columns integrate finite support so event can spread across windows(1);128ms is not established event duration(1); choose A for timing while acknowledging poorer frequency localisation(1); require actuation log/independent event timestamp or a justified model for exact timing(1). Do not accept a fixed physical event claim based solely on window length.

## Q5 Colour plot interpretation — CLO4,4marks
Two cells of equal display reference show density1e−4 and1e−6FS²/Hz. Calculate their dB values; explain why a taller narrow ridge in the long-window panel need not mean greater total acoustic power.
Answer:−40dB,−60dB(1each); density distributes energy over frequency/window-dependent shape(1); compare integrated quantities under valid calibration rather than interpret density maximum as acoustic power(1). No calibrated-power claim for these data.

## Q6 Industrial selection — CLO2,6marks
A normal-labelled valve recording contains an apparent brief broadband stripe. Engineer asks whether leakage occurred. You have16kHz audio and two window options16/128ms; no pressure calibration or actuation log. Choose settings for locating20ms-scale activity and state what more is needed.
Answer:16ms as better initial timing support(1); choose hop≤8ms for a readable sampling of window positions, not guaranteed8ms independent resolution(1); use identical stated density colour reference and inspect valid full-window region(1); classify stripe as observed acoustic activity, not confirmed leakage(1); request actuation/background comparison(1), and additional fault-specific corroboration/inspection or calibrated sensing for a leakage decision(1). Alternative hop accepted with reason.

## Q7 Python interpretation — CLO3,5marks
Run notebook changing only `hop_exercise`128→64 at fixed L256. Report frame counts and unchanged Tw/df; explain one limitation using the measured spectrogram.
Answer: correct execution with measured provenance and plotted axes(1);160000 samples yields1249frames atH128 and2497atH64 using full windows(1); Tw16ms(1); df62.5Hz(1); scientifically qualified limitation such as mixed background, edge omission, loss of spectral separation or dependent overlapping frames(1). Counts derive from1+floor((N−L)/H); expression is supplied computation, not a new assessed theory topic.
