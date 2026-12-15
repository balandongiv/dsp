# F independent code review — pass 2 (in progress)
Pass 2 adds actual-helper edge/reference tests, output/text crosschecks, student/lecturer code correspondence and visual recheck after the W06 figure-label revision. It is not a second static approval label. Original pass-1 hashes are retained in Code_Validation/F_Pass_1_Execution_Snapshot.json; current run records retain revised source hashes.

|Week|Substantive second check|Status|
|---|---|---|
|01|Checked original source timestamps are retained while plotting uses declared nominal clock; six-value crop reference and full/zoom unit correspondence.|Acceptable|
|02|Checked inverse cosine equality does not extend to arbitrary sine phase without sign; resample_poly occurs before discard and cannot repair ADC aliasing; plotted rate axes and units.|Acceptable|
|03|Executed actual quantiser against invalid bits/range/NaN and bipolar midpoint/upper-end tests; separated deterministic reconstruction error from stochastic uncertainty claims.|Acceptable|
|04|Executed actual local_rms at window1, full record, oversized error and direct complete-window reference; new window comparison graph inspected.|Acceptable|
|05|Rechecked finite support and valid timestamps; plateau argmax not used as delay; positive-pulse centroid shift correctly4samples for9tap average.|Acceptable|
|06|Lead revised both notebook ylabels after F1 clipping finding. Both notebooks independently rerun PASS; revised figure inspected, labels now fit. Additional actual helper odd-length/padded amplitude and Nyquist checks PASS.|Closed minor finding|
|07|Executed actual local_density:61frames for4096samples/L256/H64 and PSD integral2for2peak coherent sinusoid. Equal display reference with explicit clipping; no dB SPL claim.|Acceptable|
|08|Crosschecked STFT fixture refers to identical excerpt/start/fs; scale bounds and conservative shaded margins match output; colour magnitudes explicitly incomparable.|Acceptable|
|09|Compared printed actual pass/stop/delay to lecturer answer; dense response grid has margin but is not analytic supremum proof. Delay50samples and startup100samples correctly separated.|Acceptable|
|10|Verified printed actual order6/3SOS/cutoff~2236.56Hz and0.274–0.455ms passband delay against explanation; modified50dB design must repeat timing checks.|Acceptable|

Six extra actual-helper tests PASS in Code_Validation/actual_helper_test_log.txt. Weeks11–14 follow below.

|Week|Substantive second check|Status|
|---|---|---|
|11|Executed actual bounded_similarity on independent random reference; argument swap changes−13to+13, score magnitude≤1; invalid overlap bound rejected. Confirmed yis constructed, not independent microphone or travel-time proof.|IDs fixed; final source-hash refresh scheduled|
|12|Actually recomputed30min alternative:10020valid outputs vs9960at60min, startup/gap rules preserved. Supplied ACF uses complete contiguous block; lag60is minutes, not hours; no joined gaps or daily-cycle inference.|Acceptable|
|13|Executed actual features on DC-offset coherent sine:4complete windows,1trailing sample dropped, demeaned RMS1/sqrt2; zeroRMSandzeroMAD errors. Actual counts compared to answers; separate runs are not independent machines.|Closed: IDs added, both editions rerun PASS warning-free|
|14|Crosschecked fixed original denominator/threshold with actual table: original flagTrue, filtered flagsFalse, without claiming corrected fault labels. Median useful impulse loses timing entirely; aligned causal FIR comparison cannot remove real latency. Checked both median settings in actual table.|Acceptable|

No critical/major F defect remains. All14weeks received substantive Fchecks. Classroom Jupytertransport, clean dependencyinstallation and actualstudent executiontime remain deployment/pilot checks, never represented as completed. Exact final-source rerun is pending editorialfreeze.

## Final frozen-source evidence closure
Lead refreshed all28notebooks after finaleditorialfreeze; F independentlychecked all28recorded SHA256hashes against actualcurrent sources, every162codecell PASS, andemptyteachingcellstderr. Final_Source_Hash_Manifest.json retains exacthashes/timings/RSS andownership. This finalrun was performed bylead, while earlier all28runs were independentlyperformed byF. No repetition ofunchanged referencecases was needed. IDs/markdown/labelrevisions are included in finaltestedsource. Frontendnotebook7.6.3CLIis verified; livekernel remainsunvalidated. Exact-source refresh is COMPLETE.
