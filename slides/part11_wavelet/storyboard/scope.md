## **Part 11 — Time-Frequency Signal Analysis** (scope: lesson_plan.md plus the subtopics of index.html)

This scope is the lesson plan with the subtopics of `index.html` added under the subtopic they belong to. Lines after "*Added from index.html:*" are not in `lesson_plan.md`; the lecturer decides whether they join the plan (Plan changes sheet).

### **Learning outcomes**
1. Explain the limitations of conventional FFT when analysing non-stationary signals.
2. Differentiate STFT, continuous wavelet transform and discrete wavelet transform.
3. Interpret time-frequency representations and select suitable techniques for transient signal analysis.

### **Detailed subtopics**

**11.1 Introduction to non-stationary signals**

- Stationary and non-stationary signal characteristics.
- Changing frequency components.
- Transient events.
- Sudden signal discontinuities.
- Limitations of global Fourier analysis.

*Added from index.html:*

- Impulses and slow waves need different time scales at once.

**11.2 Short-Time Fourier Transform (STFT)**

- Sliding time windows.
- Local frequency analysis.
- Window size.
- Window overlap.
- Time-frequency representation.
- Time-frequency resolution trade-off.

**11.3 Spectrogram interpretation**

- Time axis.
- Frequency axis.
- Spectral intensity.
- Frequency variation over time.
- Transient frequency components.
- Interpretation of spectrogram patterns.
- Time-frequency features from the STFT. Read a transient's onset time and duration from the spectrogram and compare how power in a chosen frequency band changes across successive time windows.

**11.4 Introduction to wavelet analysis**

- Wavelet functions.
- Mother wavelet.
- Scaling and translation.
- Small and large scales.
- Scale-frequency relationship.
- Multiresolution analysis.

*Added from index.html:*

- Choosing a mother wavelet: Morlet for visual scalograms, db4 or sym for impulses, Haar for basic examples.

**11.5 Continuous Wavelet Transform (CWT)**

- Continuous variation in scale and translation.
- Identification of local signal characteristics.
- Wavelet scalogram.
- Interpretation of time-scale patterns.

**11.6 Discrete Wavelet Transform (DWT)**

- Multilevel decomposition.
- Approximation coefficients.
- Detail coefficients.
- Signal decomposition and reconstruction.
- Multiresolution signal representation.

*Added from index.html:*

- Empirical Wavelet Transform: adaptive frequency bands taken from the signal's own spectrum.

**11.7 Wavelet-based signal processing**

- Wavelet feature extraction.
- Wavelet denoising.
- Coefficient thresholding.
- Signal compression.
- Detection of discontinuities and transient events.

**11.8 Comparison of FFT, STFT and wavelet transforms**

- Global versus local analysis.
- Fixed versus multiresolution analysis.
- Computational considerations.
- Advantages and limitations.
- Selection of suitable methods.

*Added from index.html:*

- Wavelets complement FFT, PSD and STFT rather than replacing them.
- Pitfalls: detrend the signal, limit the decomposition depth, compare against a baseline.

**11.9 Applications**

- Machinery fault detection.
- Transient acoustic event analysis.
- Robotic motor condition monitoring.
- Biomedical signal analysis.
- Time-frequency input representations for AI.

*Added from index.html:*

- Early bearing impacts in noisy vibration (predictive maintenance).
- Tracking gearbox faults as machine speed changes.
- Solar PV DC arc detection before fires start.
- Non-stationary DC bias in utility transformers.
- Acoustic crack onset timing across structures.
- Wavelet packet sub-bands against impulsive noise in factory wireless links.
- Learnable wavelet layers in fault-detection AI.
- Edge scalogram CNNs on the shop floor.
- Digital twins and explainable alarms.

### **Motor monitoring investigation across Parts 10–12**

Use the same vibration and acoustic recordings throughout. In Part 10, estimate the delay with cross-correlation. In Part 11, locate a short burst in each spectrogram. In Part 12, align the recordings and decide whether both sensors support the same conclusion.
