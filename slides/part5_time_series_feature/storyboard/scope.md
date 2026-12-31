## **Part 5 — Time-Series Features and Signal Interpretation: union of all inputs**

Scope of the storyboard. Union of lesson_plan.md [plan], the Word report [report] and the existing deck index.html with extra_feature.md [deck].
The lesson plan itself is unchanged; every addition is a proposal on the sheet "Plan changes".

### **Learning outcomes**

1. Calculate time-domain features from a sampled segment.
2. Compare vibration level, peaks and distribution shape.
3. Explain how preprocessing changes feature values.

### **Detailed subtopics**

**5.1 Segmentation and signal level**

- Fixed windows. [plan, deck]
- Sliding windows and overlap. [plan]
- Mean and median of a window. [plan, report]
- Variance and standard deviation. [plan, report]
- Peak and peak-to-peak amplitude. [plan, report]
- Root mean square (RMS) as a measure of vibration level. [plan, report, deck]
- Mean absolute value (MAV) and log detector. [deck]
- Robust spread: median absolute deviation (MAD) and interquartile range (IQR). [deck]

**5.2 Peaks compared with the level**

- Crest factor as absolute peak divided by RMS for a nonzero signal. [plan, report, deck]
- Shape, impulse and clearance factors. [report]
- Effect of clipping on peaks and crest factor. [plan, deck]

**5.3 Distribution shape**

- Skewness and asymmetry of the amplitude histogram. [plan, report, deck]
- Kurtosis and sensitivity to extreme values. [plan, report, deck]
- Effect of one isolated spike. [plan, deck]
- Effect of window length on feature values. [plan, deck]

**5.4 Speed of change and short impacts**

- Zero-crossing rate. [report]
- Teager-Kaiser energy operator (TKEO). [deck, report]
- Hjorth parameters: activity, mobility and complexity. [deck]

**5.5 Counting activity in muscle signals**

- Waveform length (WL). [deck, report]
- Slope sign changes (SSC). [deck]
- Willison amplitude (WAMP). [deck]

**5.6 Order, patterns and repetition**

- Shannon entropy of a window. [report]
- Permutation entropy. [deck, report]
- Autocorrelation as a repetition feature, first look only; details in Part 10. [deck]

**5.7 From features to a decision**

- How preprocessing changes feature values: offset, drift and mean removal. [plan LO3, deck]
- Combining features into a diagnostic pattern. [deck]
- Step-wise summary features and slopes of a process recipe. [report]
- Motor vibration comparison: healthy, early fault and clipped record. [plan timetable, deck]
- Features as input for small AI models on the sensor. [report]

**5.8 Where time-domain features fail**

- Late-stage bearing damage: kurtosis and crest factor fall again. [report]
- Order blindness: shuffled samples keep mean, RMS and kurtosis. [report, deck]
- Change of speed, load or machine shifts the features. [report]
- Averaging hides short events, and noise covers weak ones. [report, deck]

### **Lesson plan**

| Duration | Learning activity |
| --- | --- |
| 15 min | From waveforms to features |
| 40 min | Segmentation, mean and spread |
| 45 min | RMS and crest factor calculations |
| 40 min | Skewness and kurtosis |
| 40 min | Motor vibration comparison |
| **180 min** | |
