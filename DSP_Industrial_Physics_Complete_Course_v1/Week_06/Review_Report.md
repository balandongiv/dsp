# Week6 author self-check — v0.2
Role B06 read approved author contract and canonical documents; no other week edited. Eight required files supplied, A–J index included.120 min=10+25+15+40+25+5. Three measurable LOs map primary CLO1/2/3. One measured rig investigation; reference-tone comparison supports FFT scaling/leakage, Welch is introductory density comparison, no STFT/wavelet/filter survey. Seven marked questions include numerical stimuli and answers. Window-sum amplitude normalisation, even/odd endpoint factors and Welch squared-window density distinguish units. No claim of independent reviewer approval or quality score.

Code execution evidence pending author run below. Independent F/D/G/C/J/I/H/K reviews and two substantive revision/recheck passes remain release gates. No actual student delivery timing or confirmed stationarity is claimed. Native amplitude calibration unverified, nominal clock approximation explicitly retained.

## Author execution
Both notebooks PASS in distinct fresh Python subprocesses, all code cells in order using Matplotlib Agg. Lecturer 1.379s; student 1.227s. Actual256001-value Paderborn source,1s segment,N64000;FFT grid1Hz,Welch grid4Hz. Assertions pass:50 Hz/2 V,DC 3 V,Nyquist 2 V,odd-length 2 V,integrated reference PSD 2 V²,finite measuredPSD. Python 3.12.14;NumPy 2.3.5;SciPy 1.17.0;Matplotlib 3.10.8. Notebook-kernel execution unavailable due environment socket restriction, centrally confirmed; no notebook-kernel pass claimed. Exact console evidence in author_execution.json.

## Revision cycle 1 — F visual evidence
Independent generated PNG showed an overlong vertical amplitude/PSD label clipping. Both notebooks now use concise two-line native-unit labels, retaining uncalibrated provenance in text. The same two-line style is used for the reference-voltage panel. F will re-execute and inspect changed figures.

## Specialist revision — D/I pass 1
Clarified selected dataset identity and W12→W13 transfer, explicitly labelled W11 illustrative score-table stimulus, qualified Welch integral as an estimate under processing conventions, and distinguished FIR finite support length from every tap being nonzero, as applicable. Numerical algorithms unchanged; independent second-pass recheck requested.

## Revision cycle — H student diagnostic response
Added explicit supplied-check guidance and unit table (W6), explained the deliberate PSD→STFT-magnitude/CWT-magnitude representation change (W8), and identified the raw gain/offset overlay as context rather than a timing display (W11). These changes address exact student interpretation risks without adding algorithms or class time. H recheck requested.

## Substantive teaching revision — J pass 1
Core: calculate fs/N, check one known-tone amplitude and units, distinguish amplitude U from density U²/Hz, and change acquired duration once. Endpoint/DC/Nyquist/odd-length and PSD-integral assertions are run-only supporting checks, with internals non-assessed. Welch segmentation code is supplied. The second Welch-duration modification is stretch only: provided comparison 0.25 s gives 4 Hz grid and 0.5 s gives 2 Hz grid at fs=64000. At practical minute 20 stop parameter exploration until each pair has a measured two-panel plot and a correct unit statement. Minimum hand-in: one frequency/grid statement, the plot and a justified duration choice. Protect interpretation time; do not require students to explain every assertion.
This changes required student work and stop rules, not contact minutes or verification assertions. J must inspect the actual revised plan/notes/notebook before closing overload findings.

## Final disposition — delivery v1.0
All required C/D/F/G/H/I/J/K reviewer passes and actual rechecks are complete for this week; earlier pending statements are historical author-stage records. See Final_Quality_Audit/<Role>_Pass_1.md and <Role>_Pass_2.md for independent findings/closure evidence, plus the quality scorecard. Lead component scores (accuracy,physics,clarity,code/data,CLO,consistency,time)=(19, 19, 13, 14, 10, 10, 8), total=93/100.
Status: REVIEWED TEACHING-PILOT CANDIDATE; local Jupyter deployment and real-student timing/comprehension remain unvalidated. Both final lecturer/student code sequences pass with matching source hashes; this does not mean TCP/IPC Jupyter transport passed. Full outstanding limitations are in Final_Quality_Audit/Outstanding_Issues.md.
