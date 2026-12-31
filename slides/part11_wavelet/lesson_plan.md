## **Part 11 — Time-Frequency Signal Analysis**

[Spectrogram Computation with Signal Processing Toolbox - MATLAB & Simulink](https://images.openai.com/static-rsc-4/Q31gjd8pjibonLZuodviTxY6xFj9MzzZRsu0fFHYwQs7Kxd182NazYYJkEkmeMnZKplR34_HKZWH6kO78-gAiDt115DFGh6Dzobk-yrF5nqaBziMwcva1e88ljKP1SRCdLQr_fbKQskSwpLMGWbxdeFo8Svkc2HFV7keLF1h8XE?purpose=inline)

**STFT and spectrogram**

Identifies changes in frequency content over time using fixed-length windows.

[時間-周波数解析と連続ウェーブレット変換 - MATLAB & Simulink](https://images.openai.com/static-rsc-4/eYWeXyAJJ9gs4IQVuaM_Cl0JinEqwQgwvbKgX6M74hXGTrjBHsQK_R8KYhfeEiGL8iKlRIWcDFI8YlYiDpEh9xowrGO1NzrKK6ALso412r3ws57HVVYvcKFwCFpU3s5F3QhdiNrVYWAQ_oxCY1BetEbGZiQaIm1svmOFpUihHOo?purpose=inline)

**Wavelet transform**

Analyses signal features across different time scales and resolutions.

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
- Time-frequency features from the STFT. Read a transient’s onset time and duration from the spectrogram and compare how power in a chosen frequency band changes across successive time windows.

**11.4 Introduction to wavelet analysis**

- Wavelet functions.
- Mother wavelet.
- Scaling and translation.
- Small and large scales.
- Scale-frequency relationship.
- Multiresolution analysis.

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

**11.9 Applications**

- Machinery fault detection.
- Transient acoustic event analysis.
- Robotic motor condition monitoring.
- Biomedical signal analysis.
- Time-frequency input representations for AI.

                                      |

### **Motor monitoring investigation across Parts 10–12**

Use the same vibration and acoustic recordings throughout. In Part 10, estimate the delay with cross-correlation. In Part 11, locate a short burst in each spectrogram. In Part 12, align the recordings and decide whether both sensors support the same conclusion.
