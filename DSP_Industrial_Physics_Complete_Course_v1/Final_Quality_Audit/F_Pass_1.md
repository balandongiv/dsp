# F independent code review — pass 1
Read approved COURSE_MASTER v0.2, TOPIC_BOUNDARIES and REVIEW_PROTOCOL. Cell indices below are zero-based. Independently executed lecturer and student versions in separate fresh Python/IPython subprocesses; all teaching code cells execute. This is genuine execution, but not validation of Jupyter kernel transport, which is socket-blocked. Figures retained in Code_Validation/fresh_process.

|Week|Finding|Specific numerical/source inspection and visual check|
|---|---|---|
|01|Acceptable|Cells4/6/11: finite measured array, nominal sample clock and right-exclusive crop; zoom changes display only. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|02|Acceptable|Cells3/7/9: 180→20Hz cosine equivalence, 120→80Hz, safe-stage prefilter before decimation; no claim to undo original ADC aliasing. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|03|Acceptable|Cells3/5/8/10: midpoint bins, overloaded upper endpoint, half-step only in range; measured digital data explicitly degraded further. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|04|Acceptable|Cells5/7/9: raw mean-square identity, ddof0/1 distinction, complete trailing RMS support, comparison output lengths. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|05|Acceptable|Cells5/7/9: full/valid alignment, finite zero extension, linearity, positive-pulse centroid delay and constant startup; no energy conservation claim. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|06|Minor improvement, assigned lead|Cells4/5/9: coherent gain, odd/even/DC/Nyquist scaling, integrated Welch mean square; grids separated from resolving ability. Figure cell9 top long vertical amplitude label extends beyond panel; shorten/wrap and rerender before closing.|
|07|Acceptable|Cells5/7/8/10: synthetic chirp ridge <15Hz error, PSD scale, shared colour reference, centre frame time and overlap frame counts. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|08|Acceptable|Cells3/5/6/8/10: scale/frequency inverse, synthetic interior tone and burst time, matched STFT fixture, conservative boundary margins. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|09|Acceptable|Cells3/5/7/9: response-grid pass/stop checks, known FIR impulse delay, steady-state two-tone gain, startup distinct from group delay. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|
|10|Acceptable|Cells3/5/7/9: stable SOS poles, exact specification edge inclusion, passband phase derivative delay, causality, decayed tail and stricter target. Representative lecturer figure visually inspected: axes, units, legends readable; no clipping found.|

## Supporting tests
12 independent controlled reference unittest cases PASS; prepared validator reloads all13 files with SHA256, array/rate/shape contracts and timestamp checks PASS. These checks do not assert producer calibration. No stderr/warnings recorded in W01–10 executed cells.

## Execution limits
A fully isolated new dependency installation and interactive Jupyter transport require a classroom machine. Current runtime dependencies were checked and executed; fresh per-notebook namespace means no hidden cross-notebook state. Measured data are loaded offline: original retrieval evidence is maintained by E, while F independently reloaded and checked the prepared files. No claim that each notebook redownloads full archives. W11–14 subsequently completed and independently executed below.

## W11–14 first independent pass
|Week|Finding|Specific evidence|
|---|---|---|
|11|Minor notebook metadata warning, lead assigned|Both editions code PASS. Cells3–10: overlap-energy correlation bound, −17 reference; actual −64lag/4ms constructed delay, score0.999999999998 and restricted false choice−16. Source missing cellIDs gave nbformat future-warning before execution; lead added deterministic IDs. Final exact-source rerun scheduled after editorial freeze. Cell8 correlation figure visually readable.|
|12|Acceptable|Both editions PASS. Actual10080rows,2NaNs, 60s steps;60min complete summaries9960, first contiguous720min ACF correctly centred with fixed energy denominator. Cell5 domestic kW/time figure readable with unspecified timezone clearly shown.|
|13|Minor notebook metadata warning, lead assigned|Both editions code PASS. Actual separate baseline/calibration/evaluation files; q6selected with0calibration flags, held-out normal0/16 and three KA01files16/16; q3exploratory normal4/16 matches answer. RawMAD zero rejected. Cell9 descriptors and dimensionless score figure readable. Lead added deterministic IDs to both source notebooks; independent rerun PASS without warnings.|
|14|Acceptable|Both editions PASS. Actual contamination RMSE0.144067, FIR0.372820, median3 0.357245, median7 0.362846 match lecturer. Unsupported aligned FIR tail/startup excluded by common200sample trim. Actual useful impulse medians erase, FIR50sample delay. Cell6 error/reference figure readable; original is not physical noise-free truth.|

## Provisional completion status
Code verification and visual inspection complete across all14weeks. All28notebooks/162code cells independently PASS. W06label revision closed; W11/13IDmetadata fix made (W13rerun warning-free; W11codeunchanged). Final all28exact-source/hash run pending editorialfreeze, because later reviewer revisions alter markdown/IDs. This does not retract already genuine code execution; it distinguishes tested code from final packaged source hashes.

Finalclosure: pendingexact-source refresh above is nowcomplete; seeF_Pass_2 finalclosure andCode_Validation/Final_Source_Hash_Manifest.json. All28finalsourcehashes matchleadrefreshed executionevidence, independentlyaudited byF.
