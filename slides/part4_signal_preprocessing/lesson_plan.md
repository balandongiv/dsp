## **Part 4 — Signal Preprocessing and Data Quality**

[Data Preprocessing Techniques and Steps - MATLAB & Simulink](https://images.openai.com/static-rsc-4/LPxOiY8IXMkpxUcRgTEPMqgdw4xf19GcxGFubN2aNkNydLg2n7SMJ4frpsivV8MwKDapVOH6_cy07ElQb-43pKMoNBDMAF6t7k0zvgHMUYKw4zoeuHeFBomaS6gOUF8bqZML9uqu7XiOrS89oMaACyEvJnzec6Y6gC2MyWb08Go?purpose=inline)

[TinyML-Based Real-Time Drift Compensation for Gas Sensors Using Spectral–Temporal Neural Networks](https://images.openai.com/static-rsc-4/LWheqW7vwgImi0J3-3gUktMMaG0_viy-CO6Etzpho6sDo6qtJLOuzJDPZSh2ikM38aaELYVxhdJ2WQAMqIdkYV_E0gGm0SsdR0y9cYcjfHb4QCq0yp9oQWCuTEbByjQaE9ilvgJj8oOE7886VYdMoN1EWtvFCQl2afwk7HaG_U4?purpose=inline)

[GitHub - RezaSaadatyar/Time-Series-Analysis-in-Python: This repository contains Python functions for predicting time series.](https://images.openai.com/static-rsc-4/BwptZ0R-aS1g67Mq7JAsQjGlNppv0PlNGt1LZK5z9llocqD28beEGEYsdAyMRahDuzBG8rqllaSSO_PRA8FygxEwvhpHx3GrERDc-XxX-BGw20u5s6PYSFXuZlFAFxUNdBidDLXFiX4YyjZGxYtduJ-8XGSebjmTV9lEQCkSHzU?purpose=inline)

[AMT - Deployment and evaluation of a low-cost sensor system for atmospheric CO2 monitoring on a sea–air interface buoy](https://images.openai.com/static-rsc-4/QrmjCUmwkIU2YnIRsp0yCiLBHEXw_07kcsPiEnHjhDt76OZxGn_W0hHB4xeg6SEpPWZiuqFWLd-gA6oFOpkwfnZgjzGH2yLQboMHkG04ieCsXP0JNELi5ZzBEuWd0xgvB5Q3so-R0AydU4XE5dKl6qpYbCH_xc-CH86F4nzaScU?purpose=inline)

13

### **Learning outcomes**

1. Identify common data quality problems in digitally acquired signals.
2. Select appropriate preprocessing techniques for correcting signal quality issues.
3. Evaluate how preprocessing affects subsequent signal analysis and interpretation.

### **Teaching order**

Preprocessing improves signal quality: first find the faults, then repair them. Each topic takes care of what the one before could not do. The section numbers below stay as they are, because the storyboard and the slides refer to them.

| Topic | Name | Sections | What is still missing, so the next topic is needed |
| ----- | ---- | -------- | -------------------------------------------------- |
| Opening | What is preprocessing, the steps, why learn it | 4.1 (overview of the steps) | |
| 1 | Clean bad readings | 4.2 (duplicates, invalid readings, irregular sampling, saturation), 4.1 (visual inspection) | The faults are found, not measured |
| 2 | Mean, median and spread (basics) | 4.1 (descriptive statistics) | Numbers do not say whether a reading is right |
| 3 | Measurement error and SNR (basics) | 4.1 (errors, accuracy, precision, reliability, SNR) | Nothing is repaired yet |
| 4 | Detect and remove outliers | 4.4, 4.2 (outliers and spikes) | A removed spike leaves an empty slot |
| 5 | Fill gaps | 4.3, 4.2 (missing data) | The record is complete, but its level is wrong |
| 6 | Correct the baseline | 4.5, 4.2 (sensor drift) | Other sensors use other units and ranges |
| 7 | Scale and split | 4.6 | The practice record was simulated |
| 8 | Applications | 4.7 | |

- Topics 2 and 3 are prerequisites that students already know: topic 2 for topics 4 to 7, topic 3 for topics 4 to 8 and Part 7. They are skipped in class and stay in the slides for self-study.
- Every topic starts with a definition of what it is about. Topics 4 to 7 each end with the same motor record before and after the improvement.

### **Detailed subtopics**

**4.1 Signal quality assessment**

- Sources of measurement errors.
- Sensor accuracy and precision.
- Signal reliability.
- Random and systematic errors.
- Signal-to-noise ratio (SNR).
- Visual inspection of raw signals.
- Overview of the five common preprocessing steps. Filtering is detailed in Part 7, alignment in Parts 10 and 12, segmentation windows in Part 5.
- Basic descriptive statistics: minimum, maximum, mean, median and standard deviation.

**4.2 Common signal quality issues**

- Missing data.
- Duplicate measurements.
- Invalid readings.
- Outliers and signal spikes.
- Sensor drift.
- Saturation and clipping.
- Irregular sampling intervals.

**4.3 Missing data handling**

- Identification of missing measurements.
- Forward and backward filling.
- Linear interpolation.
- Mean and median replacement.
- Limitations of missing-data reconstruction.
- Placing irregular samples on a regular time grid.

**4.4 Outlier detection and correction**

- Threshold-based approaches.
- Z-score.
- Interquartile range (IQR).
- Hampel filter.
- Distinguishing measurement errors from genuine abnormal events.

**4.5 Baseline correction and detrending**

- Constant baseline errors.
- Linear and nonlinear drift.
- Baseline subtraction.
- Mean removal.
- Detrending.
- Sensor offset correction.

**4.6 Signal normalisation and scaling**

- Min-max normalisation.
- Z-score standardisation.
- Amplitude scaling.
- Unit conversion.
- Selecting suitable scaling methods.
- Splitting a recording at a changepoint before scaling. First look only; windows follow in Part 5.

**4.7 Applications**

- Cleaning IoT environmental datasets.
- Correcting inaccurate robotic sensor measurements.
- Preparing wearable sensor data for AI.
- Improving the reliability of automated monitoring.

### **Lesson plan**

| Duration    | Learning activity                              |
| ----------- | ---------------------------------------------- |
| 15 min      | Investigation of poor-quality sensor data      |
| 35 min      | Signal quality problems and measurement errors |
| 25 min      | Describing a record in numbers                 |
| 55 min      | Outlier correction and missing data            |
| 35 min      | Baseline correction, detrending and scaling    |
| 15 min      | Comparative preprocessing case studies         |
| **180 min** |                                                |

**Scope:** This part focuses on data integrity. Systematic smoothing and digital filter design are reserved for Part 7.
