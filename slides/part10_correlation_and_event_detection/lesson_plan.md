## **Part 10 — Correlation and Signal Event Detection**

[Correlation in Signal Processing](https://images.openai.com/static-rsc-4/-bmPQZeHc0E-EW0ff3tNO7bEyy61b15ikHtSmuLBoVF9zrW3j-4mrp0_7HJIcbrH_rPGBQEVcOjvLCgfG3XWIeMxHcEyUgBN0KTW41DPyk-tyCn7FITk30QfDGRTgZejHfqkT8qRyqlgjjLp2J9n_TiOovAWTuvyCODOfGv566A?purpose=inline)

[Applications](https://images.openai.com/static-rsc-4/fz0ndkmkbAn_-DWWPA8fEIREkQYA64SlnLCMzpf2_PDwj-yNKzcTAhMfG79pdjejvflh1J_f_yu-8Qrd7RozXapgFZdmnzAsljMhnUvP-xaPH1MbGqOeD4UOoHfnf4kLQyp7XHivCGykm_bDSx8bfQR8_Z-L0AiyVb2_2U56aKU?purpose=inline)

[ECG tutorial — physio  documentation](https://images.openai.com/static-rsc-4/L2usN4pBVYPiEgMa5kIUyB4G1bZOB8PGi0gTGHtyofIOyOvSZOw8IncRQf9i0jU3bBOXki4VwOWmpqAyM1nBRr_CJHnINIZIcjwb6X5Hzf7FiCiYxboYuqOBH5l73CLoXdoduqwOfyLIteU5uWSQ5RzMg8IwdlgP2lHI4MNz5oQ?purpose=inline)

[Detecting a Signal Inside a Time Series Using MATLAB's $ \tt xcorr() $ - Signal Processing Stack Exchange](https://images.openai.com/static-rsc-4/Bn-cnX5xOB0r2NO65je3bdgCy-BVojPwt0TmjJ5aXr1TXx2X_20i-QSQjckfax2cZJF1h-O1tdPAVurySeMJyAq3c16DoI8T3yi7Nc4oCzl7lj5aOFtXEzLDk1H9VHMIc6DidHQqmGSwy-XoJG_fZ9xOv0NTOWgxUmGT4c7k49A?purpose=inline)

13

### **Learning outcomes**

1. Explain the principles of autocorrelation and cross-correlation.
2. Apply correlation, thresholding and peak detection concepts to identify events and signal patterns.
3. Interpret correlation results for measuring periodicity, similarity and time delays.

### **Detailed subtopics**

**10.1 Introduction to signal similarity**

- Signal patterns.
- Signal similarity and dissimilarity.
- Relationship between signals.
- Correlation coefficient.
- Positive, negative and zero correlation.
- Correlation versus causation.

**10.2 Autocorrelation**

- Comparing a signal with its time-shifted version.
- Lag.
- Periodicity detection.
- Repeated pattern identification.
- Interpretation of autocorrelation plots.
- Effects of noise.

**10.3 Cross-correlation**

- Comparing two different signals.
- Time shifting.
- Maximum correlation.
- Time-delay estimation.
- Normalised cross-correlation.
- Signal alignment.

**10.4 Peak and event detection**

- Local maxima and minima.
- Amplitude thresholds.
- Peak prominence.
- Peak width.
- Minimum peak distance.
- True and false event detection.

**10.5 Threshold-based detection**

- Fixed thresholds.
- Adaptive thresholds.
- Upper and lower thresholds.
- Hysteresis.
- Triggering automated events.
- False alarms and missed detections.

**10.6 Template matching**

- Reference signal patterns.
- Sliding-window comparison.
- Correlation-based matching.
- Similarity thresholds.
- Pattern detection limitations.

**10.7 Applications**

- Heart rate and heartbeat detection.
- Object counting in automated production.
- Sensor synchronisation.
- Robotic distance and time-delay estimation.
- Repetitive machinery vibration detection.
- Acoustic event recognition.

### **Lesson plan**

| Duration    | Learning activity                                |
| ----------- | ------------------------------------------------ |
| 15 min      | Introduction to signal similarity                |
| 40 min      | Autocorrelation                                  |
| 40 min      | Cross-correlation and time-delay estimation      |
| 45 min      | Peak detection, thresholds and template matching |
| 40 min      | Motor vibration and acoustic delay estimation              |
| **180 min** |                                                  |

### **Motor monitoring investigation across Parts 10–12**

Use the same vibration and acoustic recordings throughout. In Part 10, estimate the delay with cross-correlation. In Part 11, locate a short burst in each spectrogram. In Part 12, align the recordings and decide whether both sensors support the same conclusion.
