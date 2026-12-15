# H. Question bank and marking — 30 marks
Select questions within timed blocks; the entire bank is not compulsory additional class time. Conceptual C, mathematical M, practical P, evaluative E; primary CLO assigned to avoid double counting.

## Q1 (3 marks, CLO2, C/M)
For cmor1.5-1.0 at fs2000Hz, supplied centre factor1, compare scales10 and20. Which would you choose for100Hz?
Answer: 200Hz at10 (1),100Hz at20 (1), choose20 and retain wavelet/sample-rate qualification (1).

## Q2 (3 marks, CLO4, C/E)
Can a CWT magnitude colourbar marked native amplitude/library normalisation be read as PSD, and can its value0.4 be compared numerically to STFT magnitude0.4?
Answer: no PSD units U²/Hz (1); different normalisation/scale dependence (1); compare patterns/times with separate units/limits or calibrate a stated quantitative comparison (1).

## Q3 (3 marks, CLO4, C)
Why are coefficients near a record boundary treated cautiously? Would padding certify physical activity there?
Answer: analysing wavelet extends outside measured record (1); assumed continuation/padding affects coefficient (1); padding is a model, not new measurement evidence (1).

## Q4 (5 marks, CLO4, M/E; actual controlled-result stimulus)
The reference check reports a tone ridge near100Hz and a300Hz coefficient maximum near0.55s. The generated record's known300Hz burst centre is0.55s. With fs2000, maximum scale33.333, common conservative margin is134ms. Interpret the centre and boundary evidence.
Answer: supports software's approximate frequency localisation (1) and timing localisation (1); controlled centre is interior (1); margin is ceil(8×33.333)/2000=0.1335s, rounded134ms (1); this verifies controlled case only, not cause/ground truth in measured data (1). Accept actual printed ridge within stated12Hz tolerance.

## Q5 (5 marks, CLO4, E; actual measured-parameter/result stimulus)
The measured notebook prints fs64000Hz,64ms excerpt, scales8–64 and8ms common margin. It shows a supplied fixed4ms-window STFT of exactly the same mean-removed excerpt. Identify a valid comparison interval, one reason for display differences, and whether local bright activity proves an impact fault.
Answer: approximately8–56ms interior (1); scale-dependent versus fixed temporal support (1); magnitude/colour normalisation differs (1); no fault proof (1); need independently labelled repeated/calibrated operating evidence (1). Students should annotate their actual generated plot; no particular measured event time or cause is prescribed.

## Q6 (6 marks, CLO2, E; industrial selection)
An engineer needs local timing of short oscillatory vibration bursts plus slower1kHz components in a64kHz acquisition. Select STFT or CWT with a justified starting configuration and a limitation; state how the engineer could corroborate an operating event.
Answer: justified choice rather than universal winner (1); CWT example one cmor1.5-1.0 with1–8kHz scales64–8, or justified STFT window from W7 (2); adequate interior/longer record and no tiny scales (1); waveform calibration/bandwidth or scale/amplitude limitation (1); synchronised operating log/independent event annotation and repeat test (1). Do not reward sophisticated unintroduced algorithms.

## Q7 (5 marks, CLO3, P/M; runnable code interpretation)
The supplied task uses `new_freq=np.geomspace(2000,8000,40)` and `new_scales=pywt.frequency2scale(wavelet,new_freq/fs)` at fs64000. It prints maxscale32, margin4ms and array shape(40,4096). Explain each output. What if someone divided frequency by fs/2 instead?
Answer: lowest requested2kHz sets32 (1); ceil(8×32)/64000=4ms (1);40 scales ×4096 times (1); Nyquist-normalised input is twice the intended normalised frequency, halving scales and yielding twice target pseudo-frequencies under subsequent conversion (1); use Hz/fs and validate returned frequencies against target (1).

Rubric policy: credit clear physical reasoning with correct units and explicit limits, not library-name memorisation. A fault claim unsupported by reference evidence loses interpretation credit; a chosen method is acceptable when parameters and question agree.
