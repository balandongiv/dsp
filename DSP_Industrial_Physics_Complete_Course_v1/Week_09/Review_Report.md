# Week09 author review record
Author B09. Scope/time alignment self-check complete:8required files,A–J index,3primary CLOs1/2/3,exact120minutes. Concrete shared spec sent coordinator before development:64kHz,pass0–2kHz±1dB,stop5kHz–Nyquist≥40dB,causal timing≤2ms. FIR101Hamming cutoff3500Hz, verified numerical candidate has54.69dB stop margin and0.78125ms group delay. W10 must compare same band specification, not copy the cutoff convention.

Both lecturer and student full code sequences PASS in separate fresh Python processes/Agg,1.217s/1.402s; see *_author_execution.txt. Impulse response symmetry and known delay, sum coefficients and two-tone complex response assertions pass. Three figures generated and inspected; no independent execution approval claimed. Fresh Jupyter kernel sockets (TCP/IPC) are blocked by environment, so no fresh-kernel execution claim. Independent review/score/two substantive passes remain mandatory. Data calibration unverified, correct native units retained; educational bandwidth not a producer-approved diagnostic band.

## Author revision/evidence
Recorded actual pass range−0.001821…+0.016840dB, stop ceiling−54.691237dB,delay0.78125ms,cutoff−6.006533dB. Trial201taps delay1.5625ms,stopceiling−60.59344dB. Original/output RMS0.406635/0.139145 native amplitude; explicitly not proof of noise reduction. Environment Python3.12.14,NumPy2.3.5,SciPy1.17.0,Matplotlib3.10.8. Peer reviews and two-pass revision gates pending.

## Revision cycle 1 — independent C integration findings
Lead corrected central dependency setup (W7), provenance of the newly prepared STFT comparator (W8), and actual ownership of density versus amplitude-response decibel scaffolding (W9). These changes preserve one investigation and avoid implying prior coverage that did not occur. Recheck pending.

## Specialist revision — D/I pass 1
Clarified selected dataset identity and W12→W13 transfer, explicitly labelled W11 illustrative score-table stimulus, qualified Welch integral as an estimate under processing conventions, and distinguished FIR finite support length from every tap being nonzero, as applicable. Numerical algorithms unchanged; independent second-pass recheck requested.

## Student diagnostic revision — H pass 1
Timing guide: 50 samples is the coefficient-centre delay for this symmetric FIR; 100 startup samples lack a full observed input history. These are different statements, and neither predicts every arbitrary waveform peak.
Added as a scaffold for an existing task rather than a new investigation. H second-pass actual inspection requested.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 19, 14, 14, 10, 10, 9), total=95/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
