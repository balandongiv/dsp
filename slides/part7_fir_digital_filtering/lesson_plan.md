## **Part 7 — Digital Filtering: FIR and IIR**

### **Types of frequency-selective filters**

**Low-pass filter**

Retains low frequencies

**High-pass filter**

Retains high frequencies

**Band-pass filter**

Retains a frequency range

**Notch filter**

Rejects a narrow frequency band

### **Learning outcomes**

1. Differentiate FIR, IIR and common nonlinear filtering approaches.
2. Select appropriate smoothing and frequency-selective filters for different signals.
3. Evaluate filter performance based on noise reduction, frequency response and signal distortion.

### **Detailed subtopics**

**7.1 Introduction to digital filtering**

- Purpose of digital filters.
- Signal components and unwanted noise.
- Filter inputs and outputs.
- Linear and nonlinear filtering.
- Causal and non-causal filtering.
- Real-time versus offline filtering.

**7.2 Basic smoothing techniques**

- Moving average filter.
- Weighted moving average.
- Exponential smoothing.
- Median filter.
- Savitzky–Golay filter.
- Effect of window size on signal quality.
- Noise reduction versus information preservation.

**7.3 Fundamental filtering concepts**

- Impulse response.
- Filter coefficients.
- Convolution as weighted summation.
- Feedforward filtering.
- Feedback filtering.

**7.4 Finite Impulse Response (FIR) filters**

- Basic operating principle.
- Non-recursive implementation.
- Moving average as a simple FIR filter.
- Filter order.
- Stability.
- Linear-phase capability.
- Computational requirements.

**7.5 Infinite Impulse Response (IIR) filters**

- Basic operating principle.
- Recursive implementation.
- Feedback coefficients.
- Exponential smoothing as a first-order IIR filter.
- Butterworth filter.
- Filter order and stability.
- Computational efficiency.

**7.6 Frequency-selective filtering**

- Low-pass filter.
- High-pass filter.
- Band-pass filter.
- Band-stop filter.
- Notch filter.
- Cut-off frequency.
- Passband, stopband and transition band.

**7.7 Filter performance evaluation**

- Frequency response.
- Phase response.
- Signal distortion.
- Time delay.
- Noise reduction.
- Filter stability.
- FIR versus IIR selection.

**7.8 Applications**

- Removing high-frequency sensor noise.
- Removing power-line interference from biomedical signals.
- Smoothing robotic sensor measurements.
- Selecting machinery vibration frequency bands.
- Improving input signal quality for AI.

### **Lesson plan**

| Duration    | Learning activity                                |
| ----------- | ------------------------------------------------ |
| 15 min      | Introduction to filtering                        |
| 40 min      | Smoothing and weighted summation                 |
| 45 min      | FIR and IIR operating principles                 |
| 45 min      | Frequency-selective filters                      |
| 35 min      | Filter comparison using graphical demonstrations |
| **180 min** |                                                  |

**Scope:** Detailed filter coefficient derivation, Z-transform calculations and pole-zero analysis are not required.
