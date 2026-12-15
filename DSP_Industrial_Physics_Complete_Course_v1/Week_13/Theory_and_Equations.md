# E. Mathematics — Week 13
Notation: x[n] is one measured vibration record, in native amplitude U; n is an integer sample index. fs=64000 samples/s nominal. No acceleration calibration is asserted. Each feature uses a complete nonoverlapping 0.25 s window: L=fs T=16000 samples. Drop trailing incomplete samples, report the count; do not pad or cross recording boundaries. Sample-index/fs is the nominal time convention, not precision clock metrology.

## Essential retrieval: offset removal, RMS and crest factor
\(\bar x=L^{-1}\sum_{n=0}^{L-1}x[n],\quad y[n]=x[n]-\bar x\).
\(R=\sqrt{L^{-1}\sum_n y[n]^2},\quad C=\max_n|y[n]|/R\).
R has U, C is dimensionless; L is sample count. Use R for variation energy amplitude and C for relative peakiness after removing the local offset; declare this processing because raw RMS includes DC. For y=[-1,1,-1,1] U, R=1 U and C=1. For y=[-1,0,0,1], R=0.7071 U and C=1.4142. These compare waveform shape, not fault causes. Do not compare different sensor gains or different window lengths without justification; peaks and crest depend on window length and noise. C is undefined for R=0: this implementation raises a clear error rather than inventing zero. No lengthy W4 derivation.

## Essential: baseline median and raw MAD
For each feature j and baseline windows i=1..M:
\(m_j=\operatorname{median}_i f_{ij},\quad d_j=\operatorname{median}_i|f_{ij}-m_j|\).
f_ij is feature j in window i; m_j and d_j have the feature's units. Use only healthy recording 1 for fitting. Robustness concerns outlying feature values, not immunity to wrong operating states or insufficient coverage. A baseline [1,2,3,4,5] U gives m=3 U, d=1 U. Do not fit a reference to a mixture of healthy and damaged evaluation recordings. If d is zero or numerically negligible relative to feature scale, stop and request another baseline/feature or a justified engineering tolerance. Do not divide by an arbitrary epsilon and call its huge scores meaningful.

## Essential: screening score and threshold
\(S_i=\max_{j\in\{R,C\}} |f_{ij}-m_j|/d_j,\quad a_i=\mathbb{1}(S_i>q)\).
S_i and q are dimensionless; a_i is a Boolean flag. Absolute deviations allow both increases and decreases; the max flags either feature. Raw MAD has no 1.4826 correction here. S=4 does NOT mean four Gaussian standard deviations or a probability. With m_R=0.40 U, d_R=0.01 U, m_C=10, d_C=1, features R=.44 U,C=9 give S=max(4,1)=4; q=3 flags, q=4 does not under strict >. Floating arithmetic near boundaries needs tolerances in controlled tests, not changing the declared policy.
Choose the smallest predeclared q in [3,4,6] giving zero flags on separate healthy recording 2; if none qualify, use 6 but explicitly report unmet calibration target and request redesign. The candidate set is pedagogical, not an industry standard; evaluate alternative targets only in a later independent validation. Choosing q on damaged test scores leaks evaluation information. Calibration zero is not a guaranteed false-positive rate.

## Essential: labelled-normal evaluation fraction
\(\widehat p_{\mathrm{normal\ flag}}=F/N_0\), where F counts flagged held-out labelled-normal windows and N0 is their count. Both counts are dimensionless; the ratio estimates the observed window false-positive fraction relative to dataset labels only. Example 4/16=.25=25%. Zero/16=0% observed, not zero population risk. Windows in one four-second run are dependent; do not use binomial confidence intervals or claim 16 independent machines. There is just one held-out normal recording; collect many independent recordings/operating states for generalisation. Damaged-label flag fraction D/Nd is descriptive sensitivity to these three rig records, not proven detection performance in deployment.

Supporting: effects of peak sensitivity, window duration and sensor gain on features; multiple-feature max increases opportunities for a flag. Advanced/excluded: density models, machine learning, probabilistic anomaly scores, formal extreme-value thresholds. W14 will compare whether cleaning reduces contamination while preserving these indicators; never optimise cleaning to make anomalies disappear.

## Source and authorship of the screen
[SciPy median_abs_deviation documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html) defines raw median absolute deviation and distinguishes optional normal scaling. This lesson deliberately uses raw MAD (scale1); it does not apply Gaussian1.4826 scaling. The two-feature maximum score, candidate thresholds3/4/6 and calibration target are course-authored teaching choices, not a published industrial standard or a recommendation validated by that API reference.
