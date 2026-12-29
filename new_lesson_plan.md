# **Proposed 14-Part Lesson Plan**

## **Applied Digital Signal Processing (DSP)**

This revised course emphasises the understanding, selection, application and evaluation of signal processing techniques in real-world systems, rather than mathematical derivations or programming.

IoT, intelligent sensors, robotics, artificial intelligence and automated monitoring will be integrated as application examples throughout the semester.

### **Course structure**

| Component           | Description                                                                                             |
| ------------------- | ------------------------------------------------------------------------------------------------------- |
| Duration            | 14 parts                                                                                                |
| Lecture duration    | 120 minutes per part                                                                                    |
| Total contact hours | 28 hours                                                                                                |
| Teaching approach   | Application-oriented and conceptual                                                                     |
| Mathematics         | Essential equations and intuitive explanations                                                          |
| Programming         | Not required                                                                                            |
| Learning activities | Interactive simulations, graphical demonstrations, case studies, calculations and signal interpretation |

## **Overall course learning outcomes (CLOs)**

Upon completion of this course, students should be able to:

1. **Explain** the fundamental principles of digital signal acquisition, representation and processing.
2. **Apply** appropriate signal processing techniques to analyse, filter and interpret digital signals.
3. **Evaluate** the performance and suitability of different signal processing methods for real-world problems.
4. **Propose** appropriate signal processing solutions for intelligent sensing, robotics, IoT, AI and automated monitoring applications.

## **Lecture overview**

| Part | Lecture topic |
| ---- | ------------------------------------------------------ |
| 1 | Introduction to Digital Signal Processing |
| 2 | Sampling, Digitisation and Aliasing of 1D Signals |
| 3 | Digitalisation of Images and Multidimensional Signals |
| 4 | Signal Preprocessing and Data Quality |
| 5 | Time-Series Features and Signal Interpretation |
| 6 | Frequency-Domain Signal Analysis |
| 7 | Digital Filtering: FIR and IIR |
| 8 | Kalman Filtering and State Estimation |
| 9 | Adaptive Signal Processing |
| 10 | Correlation and Signal Event Detection |
| 11 | Time-Frequency Signal Analysis |
| 12 | Multisensor Signal Processing and Sensor Fusion |
| 13 | Machine Learning and Deep Learning for Signal Classification and Pattern Recognition |
| 14 | Time-Series Forecasting and Predictive Monitoring |

# **Module 1 — Acquire and Represent**

## **Part 1 — Introduction to Digital Signal Processing**

[Sulzer Sense | Industrial condition monitoring and predictive maintenance | Sulzer](https://images.openai.com/static-rsc-4/umsqgxIa3-HlmC_wwBRK4df1Cpmbwnm23gcSG1b-2EwLkYzEz8jXpHH8kpJTpQOC-LEf4z9pN5osIDw3XaMdR0X6sX2aJsbQkhT68bP0LP-d6TLAy_C7qk1VRvw3CgCFF6rWVshcgqx6r-5uk5TXzbe0kNoaS8vZaBGX0Xhhk8A?purpose=inline)

[Diez grandes marcas taiwanesas estarán presentes por primera vez en la BIEMH - Onda Vasca](https://images.openai.com/static-rsc-4/ypLOapxmnUFMzO6SCjxFXS7AokYvjHFPFdN6Kp_Hk7OrEbv0LT5YnfRdMTV1YyAfKhfq9KJSyOzrGb1LjCXhCqcAf2WPrtLiudi58kFkcr7IeY-aSIhE_H2RmkTmzUeaB45NN1QMabX-zWlLVaZb331mQ9WyxjvGoVrriXxilVQ?purpose=inline)

[Digitale Diagnostik & EKG | Dr. med. Gazi Keskin](https://images.openai.com/static-rsc-4/xUS80vOVSFdUNPPoCU4VLtLe2LvcuhirVNOil4GoVlnSFlD8BtwuFkc-GM-Q51RHYs28GDTeUBOFJZB1spwhZZ-3sCbijyRm2nlRpjW9fIG6IsVGFT0Xj30iaz0QGynwiwkZyDs39qhAiKdPSec-7fz8jHH_zz2cNklfO9mc39Y?purpose=inline)

[LoRaWAN  – OpenELAB Inc.](https://images.openai.com/static-rsc-4/GA1tOzyJZQrZoHBpTz7xaCfHXHVAg3ZqfN7aVJSR9LcFosv-rLnAYQy1cAKfiOpkSiOBLEO18qYYTeB8n6A0ONa3t0rISbiVMjuB8zpWKbZmZf_psWZ0XFd29c3XDKCX80nwces5sPCa6Yjymm3LLDNiyzpz-trXub2Egslpx5M?purpose=inline)

12

### **Learning outcomes**

By the end of this lecture, students should be able to:

1. Differentiate between common types of signals and their characteristics.
2. Explain the fundamental stages of a digital signal processing system.
3. Identify appropriate signal processing applications in modern intelligent systems.

### **Detailed subtopics**

**1.1 Introduction to signals**

- Definition of a signal.
- Signals as carriers of information.
- Physical quantities and measurable phenomena.
- Examples of electrical, acoustic, optical, mechanical and biological signals.

**1.2 Classification of signals**

- Analogue versus digital signals.
- Continuous-time versus discrete-time signals.
- Periodic versus aperiodic signals.
- Deterministic versus random signals.
- Stationary versus non-stationary signals.
- One-dimensional and multidimensional signals.

**1.3 Fundamental signal characteristics**

- Amplitude.
- Frequency.
- Period.
- Phase.
- Wavelength.
- Signal variation over time.

**1.4 Introduction to digital signal processing**

- Definition and objectives of DSP.
- Advantages of digital over analogue processing.
- Signal acquisition.
- Signal conditioning and preprocessing.
- Signal transformation.
- Feature extraction.
- Signal interpretation and decision-making.

**1.5 Modern applications**

- IoT-based environmental monitoring.
- Intelligent wearable sensors.
- Robotic navigation.
- AI-based signal interpretation.
- Automated equipment monitoring.
- Biomedical and agricultural applications.

### **Lesson plan**

| Duration    | Learning activity                               |
| ----------- | ----------------------------------------------- |
| 10 min      | Introduction and discussion of everyday signals |
| 25 min      | Signal classification                           |
| 20 min      | Fundamental signal characteristics              |
| 10 min      | Break                                           |
| 25 min      | DSP system architecture                         |
| 20 min      | Modern application case studies                 |
| 10 min      | Learning assessment                             |
| **120 min** |                                                 |

### **In-class activity**

Provide students with ECG, temperature, vibration, image and acoustic signal examples. Ask them to classify each signal and propose suitable processing objectives.

## **Part 2 — Sampling, Digitisation and Aliasing of 1D Signals**

### **Interactive sampling demonstration**

Low samplingModerateHigh sampling

Continuous signal

Sampled points

### **Learning outcomes**

1. Explain the principles of signal sampling, quantisation and digitisation.
2. Determine appropriate sampling frequencies to minimise aliasing.
3. Evaluate how sampling resolution and sampling frequency affect digital signal quality.

### **Detailed subtopics**

**2.1 Introduction to time-series signals**

- Time-domain representation.
- Sampling interval.
- Time stamps.
- Uniform and non-uniform sampling.
- Single-channel and multichannel time series.
- Real-time versus historical data.

**2.2 Analogue-to-digital conversion (ADC)**

- Signal acquisition from sensors.
- Sampling.
- Quantisation.
- Digital encoding.
- ADC resolution and bit depth.
- Quantisation error.

**2.3 Sampling frequency**

- Sampling rate.
- Nyquist frequency.
- Nyquist–Shannon sampling theorem.
- Undersampling.
- Oversampling.
- Aliasing.
- Anti-aliasing filters.

**2.4 Signal reconstruction and resampling**

- Interpolation.
- Linear interpolation.
- Nearest-neighbour interpolation.
- Upsampling and downsampling.
- Resampling signals with different acquisition rates.

**2.5 Practical sampling considerations**

- Sensor sampling limitations.
- Data storage requirements.
- Communication bandwidth.
- Energy consumption in IoT devices.
- Measurement accuracy and temporal resolution.

**2.6 Applications**

- Accelerometer sampling in wearable devices.
- Audio recording.
- Temperature monitoring.
- Robotic motion sensors.
- High-frequency machinery vibration monitoring.

### **Lesson plan**

| Duration    | Learning activity                                 |
| ----------- | ------------------------------------------------- |
| 10 min      | Introduction to sensor time-series data           |
| 20 min      | ADC and quantisation                              |
| 25 min      | Sampling theorem and aliasing                     |
| 10 min      | Break                                             |
| 20 min      | Reconstruction, interpolation and resampling      |
| 25 min      | Interactive sampling simulations and applications |
| 10 min      | Assessment                                        |
| **120 min** |                                                   |

### **In-class activity**

Determine suitable sampling frequencies for temperature monitoring, human movement, motor vibration and audio recording. Discuss the trade-off between signal quality, storage and energy consumption. Predict the apparent frequency of an undersampled motor vibration.

## **Part 3 — Digitalisation of Images and Multidimensional Signals**

[Digital Image Processing: A Primer PART 1 | by Sree Dhyuti Nimmagadda | Medium](https://images.openai.com/static-rsc-4/OakuXD-fTUmk9RYm22o35PXesK0uNd5RbcTPTRhwcfxDigQHt0agZxbeUhVARbqRPIEGUsVv3iBvEIWmx8cocv_H9N_DygYgh76QM4eYoyVE-GRMpFQvkly99rMTODLP8dETSvqBCmU-rlZMSVzyO4MywxdjHuqXwURxaOMp338?purpose=inline)

[YUV: Colour and Compression. If you’ve ever worked with digital… | by Deep Render | Medium](https://images.openai.com/static-rsc-4/2snbI5P87EMxp8I2tf8udNXR3XY7N9IZARC29Dt5XICXLqK9sf8k75S-bE1XIqApvgj0YbsZeJfevpQuwMvvL8Ek8RxETAnJ_sZrIhtxz7SvLrZ34LUk4MSuyygBW9cr-IGh6FvZIZcIgSbecYSodU8JTYBYBU6yUNj_h2VExZg?purpose=inline)

[LAB1: Introduction to Image Processing Using MATLAB](https://images.openai.com/static-rsc-4/XH0U_xTUH9dJwOFZtRmDu_iNLB9Kk_AeoItqW6HCSDbhtNxK69USwKNSCVq60HIcxMnt4J9BWP1HeZIMVMYvNEvMt7ga3jPH3qr5WLhXXA4Ys8hrJMuryBwXv6m_36fjPafibhkBcuYFEuJMKWU_3r6wArnoVVVgazuzFF09qYI?purpose=inline)

[Automated Defect Detection (complete pipeline and demo) | by Huseyn Gasimov | Intelec AI | Medium](https://images.openai.com/static-rsc-4/-G3NUlzFA8t_60NoXMSJFWfwDwMCihBrWNVtaf6s5UzSyv9NJtQtzTz5aCMS7y6h4rv7mr-pdVSK-HBBmrIL3tLsMFY8b77Bk0ClkmTFEslZ_Njts5w9pAW7CQy8LaW2AzcV3Hb18sRSIDc0e5NAkOBFhvGrF1uB_mwwcp-qnWM?purpose=inline)

11

### **Learning outcomes**

1. Explain how digital images and multidimensional signals are represented.
2. Analyse the effects of spatial resolution, intensity resolution and colour representation on image quality.
3. Evaluate suitable digital image representations for intelligent sensing applications.

### **Detailed subtopics**

**3.1 Introduction to multidimensional signals**

- One-dimensional time-series signals.
- Two-dimensional images.
- Three-dimensional volumetric data.
- Video as spatiotemporal data.
- Multispectral and hyperspectral signals.

**3.2 Digital image acquisition**

- Digital camera sensors.
- CCD and CMOS concepts.
- Image sampling.
- Spatial resolution.
- Pixel intensity.
- Image quantisation.
- Bit depth.

**3.3 Image representation**

- Binary images.
- Grayscale images.
- RGB colour images.
- Colour channels.
- Image matrices.
- RGB versus HSV colour spaces.

**3.4 Image quality and resolution**

- Spatial resolution.
- Intensity resolution.
- Pixelation.
- Image noise.
- Contrast.
- Brightness.
- Relationship between resolution and storage.

**3.5 Basic image analysis**

- Pixel intensity distribution.
- Image histogram.
- Histogram interpretation.
- Contrast adjustment.
- Image thresholding.
- Image resizing and cropping.

**3.6 Applications**

- Machine vision in robotics.
- Automated product inspection.
- Smart surveillance.
- Agricultural crop monitoring.
- Thermal imaging.
- AI-based object recognition.

### **Lesson plan**

| Duration    | Learning activity                               |
| ----------- | ----------------------------------------------- |
| 10 min      | Introduction to multidimensional signals        |
| 25 min      | Image acquisition and digitisation              |
| 25 min      | Image representation and colour spaces          |
| 10 min      | Break                                           |
| 20 min      | Image histogram and quality assessment          |
| 20 min      | Industrial and intelligent imaging applications |
| 10 min      | Assessment                                      |
| **120 min** |                                                 |

### **In-class activity**

Compare images with different spatial resolutions, bit depths and colour representations. Determine the most appropriate image configuration for automated defect detection.

# **Module 2 — Clean, Analyse and Filter**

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

### **Detailed subtopics**

**4.1 Signal quality assessment**

- Sources of measurement errors.
- Sensor accuracy and precision.
- Signal reliability.
- Random and systematic errors.
- Signal-to-noise ratio (SNR).
- Visual inspection of raw signals.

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

**4.7 Applications**

- Cleaning IoT environmental datasets.
- Correcting inaccurate robotic sensor measurements.
- Preparing wearable sensor data for AI.
- Improving the reliability of automated monitoring.

### **Lesson plan**

| Duration    | Learning activity                              |
| ----------- | ---------------------------------------------- |
| 10 min      | Investigation of poor-quality sensor data      |
| 20 min      | Signal quality problems and measurement errors |
| 20 min      | Missing data and outlier correction            |
| 10 min      | Break                                          |
| 25 min      | Baseline correction, detrending and scaling    |
| 25 min      | Comparative preprocessing case studies         |
| 10 min      | Assessment                                     |
| **120 min** |                                                |

### **In-class activity**

Provide a temperature sensor dataset containing missing measurements, unrealistic values, baseline offsets and sensor drift. Ask students to identify each problem and recommend a suitable preprocessing method. Retain an original and a corrected motor vibration segment for Part 5.

**Scope:** This part focuses on data integrity. Systematic smoothing and digital filter design are reserved for Part 7.

## **Part 5 — Time-Series Features and Signal Interpretation**

### **Learning outcomes**

1. Calculate time-domain features from a sampled segment.
2. Compare vibration level, peaks and distribution shape.
3. Explain how preprocessing changes feature values.

### **Detailed subtopics**

**5.1 Segmentation and signal level**

- Fixed and sliding windows, mean, median, variance, standard deviation and peak-to-peak amplitude.
- Root mean square (RMS) as a measure of vibration level.

**5.2 Peaks and distribution shape**

- Crest factor as absolute peak divided by RMS for a nonzero signal.
- Skewness and asymmetry. Kurtosis and sensitivity to extreme values.
- Effects of clipping, isolated spikes and window length.

### **Lesson plan**

| Duration | Learning activity |
| --- | --- |
| 10 min | From waveforms to features |
| 20 min | Segmentation, mean and spread |
| 25 min | RMS and crest factor calculations |
| 10 min | Break |
| 20 min | Skewness and kurtosis |
| 25 min | Motor vibration comparison |
| 10 min | Assessment |
| **120 min** | |

### **In-class activity**

Compare equal-length motor recordings with similar RMS values. Calculate crest factor and examine skewness and kurtosis before and after removing a suspected glitch. Explain how preprocessing could erase a genuine impact. Save the feature values for Part 13.

## **Part 6 — Frequency-Domain Signal Analysis**

### **Interactive frequency decomposition**

Time-domain signalIdealised frequency spectrum

Include second frequency component (8 Hz)

### **Learning outcomes**

1. Explain the relationship between time-domain and frequency-domain representations.
2. Interpret frequency spectra obtained using Fourier-based analysis.
3. Evaluate factors affecting spectral accuracy and frequency resolution.

### **Detailed subtopics**

**6.1 Fundamentals of frequency analysis**

- Time domain versus frequency domain.
- Sinusoidal components.
- Fundamental frequency.
- Harmonics.
- Amplitude and phase.
- Frequency decomposition.

**6.2 Fourier-based transformations**

- Introduction to Fourier series.
- Fourier Transform (FT).
- Discrete Fourier Transform (DFT).
- Fast Fourier Transform (FFT).
- Relationship between DFT and FFT.
- Computational advantages of FFT.

**6.3 Frequency spectrum interpretation**

- Frequency bins.
- Magnitude spectrum.
- Phase spectrum.
- Power spectrum.
- Power spectral density (PSD).
- Dominant frequency (the frequency of the largest peak in the band of interest).
- Harmonic amplitudes at multiples of a known fundamental frequency, such as the motor rotation frequency.
- Frequency-band power (total power in a selected band, estimated from the PSD).

**6.4 Factors affecting frequency analysis**

- Sampling frequency.
- Number of samples.
- Signal duration.
- Frequency resolution.
- Spectral leakage.
- Zero-padding and its limitations.
- Effect of measurement noise.

**6.5 Windowing techniques**

- Rectangular window.
- Hann window.
- Hamming window.
- Effect of window selection on spectral leakage.
- Trade-off between frequency resolution and leakage reduction.

**6.6 Applications**

- Machinery vibration monitoring.
- Acoustic event identification.
- Motor rotational frequency analysis.
- Robotic resonance detection.
- Frequency-based feature extraction for AI.
- Electrical power quality monitoring.

**6.7 Limitations of FFT**

- Limited temporal localisation.
- Difficulties interpreting rapidly changing signals.
- Introduction to the need for time-frequency analysis.

### **Lesson plan**

| Duration    | Learning activity                                    |
| ----------- | ---------------------------------------------------- |
| 10 min      | Introduction to frequency components                 |
| 25 min      | Fourier Transform, DFT and FFT                       |
| 20 min      | Frequency spectrum interpretation                    |
| 10 min      | Break                                                |
| 25 min      | Frequency resolution, spectral leakage and windowing |
| 20 min      | Real-world spectrum analysis                         |
| 10 min      | Assessment                                           |
| **120 min** |                                                      |

### **In-class activity**

Provide frequency spectra from normal and abnormal rotating machinery. Ask students to read the dominant frequency and the first two harmonic amplitudes, then compare power in a specified frequency band using a prepared PSD. Discuss how the window and record length affect the comparison. Save the harmonic amplitudes for Part 13.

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
| 10 min      | Introduction to filtering                        |
| 20 min      | Smoothing and weighted summation                 |
| 25 min      | FIR and IIR operating principles                 |
| 10 min      | Break                                            |
| 25 min      | Frequency-selective filters                      |
| 20 min      | Filter comparison using graphical demonstrations |
| 10 min      | Assessment                                       |
| **120 min** |                                                  |

### **In-class activity**

Present several noisy signals and ask students to select a suitable filter, justify its cut-off frequency or window size, and predict its effect on the signal.

**Scope:** Detailed filter coefficient derivation, Z-transform calculations and pole-zero analysis are not required.

# **Module 3 — Estimate and Adapt**

## **Part 8 — Kalman Filtering and State Estimation**

### **Kalman filter operating principle**

**Previous estimated state**

Position, velocity or other system variables

**Prediction**

Predict the next state and its uncertainty using a system model.

**Measurement**

Noisy sensor data

**Correction**

Combine prediction and measurement using the Kalman gain.

**Updated state and uncertainty**

Repeated during the next measurement cycle

### **Learning outcomes**

1. Explain the principles of state estimation and the prediction–correction cycle of a Kalman filter.
2. Evaluate the effects of process noise, measurement noise and Kalman gain on estimated signals.
3. Determine the suitability of Kalman filtering for real-world tracking and intelligent sensing problems.

### **Detailed subtopics**

**8.1 Introduction to state estimation**

- Measured signals versus underlying physical states.
- Direct and indirect measurements.
- Limitations of conventional smoothing.
- Estimation and prediction.
- Examples of system states: position, velocity, temperature and orientation.

**8.2 Fundamental statistical concepts**

- Random measurement errors.
- Mean and variance.
- Gaussian distribution.
- Measurement uncertainty.
- Estimation uncertainty.
- Covariance concept.

**8.3 System and measurement models**

- State variables.
- State-space representation.
- State transition model.
- Measurement model.
- Constant-position model.
- Constant-velocity model.

**8.4 Noise and uncertainty models**

- Process noise.
- Measurement noise.
- Process noise covariance (Q).
- Measurement noise covariance (R).
- State estimation uncertainty (P).
- Effects of incorrect noise assumptions.

**8.5 Kalman filter algorithm**

- Initialisation.
- State prediction.
- Uncertainty prediction.
- Measurement residual or innovation.
- Kalman gain.
- State correction.
- Uncertainty update.
- Repeated estimation cycles.

**8.6 Kalman filter parameter selection**

- High versus low measurement uncertainty.
- High versus low process uncertainty.
- Trusting measurements versus model predictions.
- Responsiveness and stability.
- Effects of changing Q and R.

**8.7 Extensions of Kalman filtering**

- Classical linear Kalman filter.
- Extended Kalman Filter (EKF).
- Unscented Kalman Filter (UKF).
- Introduction to nonlinear state estimation.
- Limitations of Kalman filter assumptions.

**8.8 Applications**

- GPS tracking.
- Robotic position and velocity estimation.
- Drone navigation.
- Object tracking in computer vision.
- IoT environmental monitoring.
- Intelligent sensor estimation.

### **Lesson plan**

| Duration    | Learning activity                                     |
| ----------- | ----------------------------------------------------- |
| 10 min      | Comparison with FIR and IIR filters                   |
| 20 min      | State estimation and system models                    |
| 20 min      | Noise and uncertainty concepts                        |
| 10 min      | Break                                                 |
| 25 min      | Kalman prediction–correction algorithm                |
| 25 min      | Interactive parameter demonstrations and case studies |
| 10 min      | Assessment                                            |
| **120 min** |                                                       |

### **In-class activity**

Use a simulated moving robot with noisy position measurements. Students compare estimated positions under different process and measurement noise settings, explaining when the filter should trust the prediction or measurement.

**Scope:** A simple one-dimensional Kalman filter can be introduced using numerical examples. Matrix-based derivations and nonlinear Kalman algorithms are introductory only.

## **Part 9 — Adaptive Signal Processing**

[La scienza negli auricolari: cos'è e come funziona l'ANC delle cuffie?](https://images.openai.com/static-rsc-4/xmA9qXtMtLj3lfVEiNJyYL8ab5dcxJVJrQH61hz0nxmJ_zw7GKCD_36UPyccMe9HWnVGz2E0C_78NjVdvv_U5OzAtMgOgBLxEtOj8HVEEcgfqllm_aibDGjpgI0MOZqVhekpEMiWcogdRWhn-Gfse05eQG_9g29OcYFWK2OdTQY?purpose=inline)

[Оптимальная линейная фильтрация: от метода градиентного спуска до адаптивных фильтров / Хабр](https://images.openai.com/static-rsc-4/ev-a-VOSJj5vJ4gXly5Rsc4MQ7HFwF3u_CWzJG4EKi-wrmHWTFUB1GnCpQdRYYN09vdQ4N3Pr05cP745uvBHiqCIQ5UlkEccawKNyzsEj61vFkHUqySf5hYXWE90zxacBOGPTRR7w4cBCtDI8rY-5cgvD9qEg7Ve8MmcvQsRaDE?purpose=inline)

[The Science Behind How Automakers Pump Sound Through Speakers To Actually Make Cars Quieter - The Autopian](https://images.openai.com/static-rsc-4/m4CXCGEa5Oeq7zDWvm6xzlgE3YSnv7Li8QHLu1ZUL1CI9-p5qbsoXSh9Svzl0TUZsTo7NgCaX_uHwIaLFxdZSoSqVwMh66RhLCr7E2VjAivNZimpfGKH5xtNzytyRV5A4gHZZq6NkfFZLcPV46mLTuM_7OPx-8xkcqJpkQXBXds?purpose=inline)

[Frequency Domain Adaptive Noise Cancellation | DSP & Audio Processing - JimmySeto.com](https://images.openai.com/static-rsc-4/0W5B4zHAL92Re0hMLbQPCtOV2TYbeDBCguJGbsrhppqr4yt5LFSRmgEVoITiPLBayq8B7_zviQ7bLj5Q8CZArdBY7dHhOYTy0NbyFICwh3-8InARXFwf9zBO9FQDs6_TCu3ycB6FuuepBzmX9apWq-H2ngMBveBeLcjdgFwalIU?purpose=inline)

11

### **Learning outcomes**

1. Explain how adaptive filters automatically adjust their coefficients in response to changing signals.
2. Differentiate fixed digital filters, adaptive filters and Kalman estimators.
3. Evaluate adaptive filtering techniques for dynamic noise reduction and signal enhancement.

### **Detailed subtopics**

**9.1 Introduction to adaptive filtering**

- Fixed versus adaptive filters.
- Time-varying signal environments.
- limitations of fixed filter coefficients.
- Automatic coefficient adjustment.
- Feedback-based optimisation.

**9.2 Adaptive filter architecture**

- Input signal.
- Reference signal.
- Desired signal.
- Filter output.
- Error signal.
- Coefficient update mechanism.

**9.3 Optimisation principles**

- Estimation error.
- Mean squared error (MSE).
- Error minimisation.
- Gradient descent concept.
- Convergence.
- Step size and learning rate.

**9.4 Least Mean Squares (LMS) algorithm**

- Basic operating principle.
- Iterative coefficient adjustment.
- Step-size selection.
- Convergence speed.
- Stability and steady-state error.

**9.5 Other adaptive algorithms**

- Normalised Least Mean Squares (NLMS).
- Recursive Least Squares (RLS).
- Conceptual differences between LMS, NLMS and RLS.
- Accuracy versus computational cost.

**9.6 Adaptive noise cancellation**

- Primary and reference signals.
- Noise estimation.
- Noise subtraction.
- Reference signal selection.
- Changing noise environments.
- Limitations when noise and useful signals overlap.

**9.7 Adaptive filtering applications**

- Active noise cancellation.
- Acoustic echo cancellation.
- Communication interference suppression.
- Robotic sensor interference correction.
- Biomedical motion artefact removal.
- Adaptive monitoring of industrial machinery.

**9.8 Comparison with Kalman filtering**

- Adaptive coefficient estimation versus physical state estimation.
- Error-driven adaptation versus model-based prediction.
- Different system requirements and application scenarios.

### **Lesson plan**

| Duration    | Learning activity                            |
| ----------- | -------------------------------------------- |
| 10 min      | Problems involving changing noise conditions |
| 20 min      | Adaptive filter architecture                 |
| 25 min      | Error minimisation and LMS principles        |
| 10 min      | Break                                        |
| 20 min      | NLMS and RLS comparison                      |
| 25 min      | Adaptive noise cancellation demonstrations   |
| 10 min      | Assessment                                   |
| **120 min** |                                              |

### **In-class activity**

Compare fixed filtering and adaptive filtering under changing noise conditions. Ask students to explain the effect of a small or large learning rate on convergence and signal quality.

# **Module 4 — Detect and Integrate**

### **Motor monitoring investigation across Parts 10–12**

Use the same vibration and acoustic recordings throughout. In Part 10, estimate the delay with cross-correlation. In Part 11, locate a short burst in each spectrogram. In Part 12, align the recordings and decide whether both sensors support the same conclusion.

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
| 10 min      | Introduction to signal similarity                |
| 20 min      | Autocorrelation                                  |
| 20 min      | Cross-correlation and time-delay estimation      |
| 10 min      | Break                                            |
| 25 min      | Peak detection, thresholds and template matching |
| 25 min      | Motor vibration and acoustic delay estimation              |
| 10 min      | Assessment                                       |
| **120 min** |                                                  |

### **In-class activity**

Provide a periodic signal and two time-shifted sensor signals. Students determine the repeating interval, estimate the time delay and identify suitable thresholds for detecting specific events.

Use paired motor recordings on a common sampling grid. Define positive lag as sound arriving later than vibration. Divide the lag at the cross-correlation peak by the sampling rate to estimate the signed delay in seconds. Save the estimate for Part 12.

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

### **Lesson plan**

| Duration    | Learning activity                                  |
| ----------- | -------------------------------------------------- |
| 10 min      | Limitations of FFT for changing signals            |
| 20 min      | STFT and spectrograms                              |
| 20 min      | Wavelet principles and multiresolution analysis    |
| 10 min      | Break                                              |
| 25 min      | CWT, DWT and wavelet applications                  |
| 25 min      | Compare motor spectrograms and locate bursts |
| 10 min      | Assessment                                         |
| **120 min** |                                                    |

### **In-class activity**

Provide a signal containing a sudden transient event and changing frequencies, together with its FFT spectrum, spectrogram and wavelet scalogram. Students estimate the transient

Locate a short burst in each motor spectrogram. Mark onset, duration and frequency band on the original time axes. Compare the onset difference with the Part 10 estimate and retain the plots for Part 12.

## **Part 12 — Multisensor Signal Processing and Sensor Fusion**

[Multi-Modal Sensor Fusion | ChipSilicon Knowledge Base](https://images.openai.com/static-rsc-4/hfsG_2JZLxKZJmUkV2Q0weai2JgAAZf3tHg36-Ut3n2B2CdBRehMRL2rLB-DJy3TVjspfhVNumAxD7jTa947enwrl4ZHo5ybHgqswsgsOX-IVZfJfTwfVEk2KBf0TUparyR9D-fXkwW7jI0ng25tDMWBZF5S3LjfvqmDry1WNBg?purpose=inline)

[Video: Real-time Flight Control: Embedded Sensor Calibration](https://images.openai.com/static-rsc-4/hkCcinMcEc0YTzdcmfBscwJmU-EAw_MDHqLBx_UXvZW-xCdVY1bSbH0hBj_pj0KdPUSyyewoBxM6O_daiAzAoXnp2EASZjSpEF6h5yoLzrHCgpYt3cF1WE4HicoZspKsseXNX1XzzcmMOpLC4JGsNOJRmU3i0_rxX0zowwishmI?purpose=inline)

[LoRaWAN  – OpenELAB Inc.](https://images.openai.com/static-rsc-4/GA1tOzyJZQrZoHBpTz7xaCfHXHVAg3ZqfN7aVJSR9LcFosv-rLnAYQy1cAKfiOpkSiOBLEO18qYYTeB8n6A0ONa3t0rISbiVMjuB8zpWKbZmZf_psWZ0XFd29c3XDKCX80nwces5sPCa6Yjymm3LLDNiyzpz-trXub2Egslpx5M?purpose=inline)

[GND: Global Navigation Dataset](https://images.openai.com/static-rsc-4/TVg2K7fhj21wOgMvjaDJd4bi8vFaQYJMdcav8mlYx3S6f5RwBRBc4qymAKp32Jhb3fu-2cznAtFNo-z43ujBdSr0duO92hGzqrc3oa2iCLw7k0_pPR_3gH5t-OnMSOM685rwl9UHbWeIThRnNUk2j0duPEEpikasQUKPZHXPiso?purpose=inline)

17

### **Learning outcomes**

1. Explain the principles and advantages of combining measurements from multiple sensors.
2. Differentiate common sensor fusion techniques and integration architectures.
3. Propose appropriate sensor fusion strategies to improve measurement reliability and state estimation.

### **Detailed subtopics**

**12.1 Introduction to multisensor systems**

- Single-sensor limitations.
- Complementary sensor capabilities.
- Redundant measurements.
- Sensor reliability.
- Measurement uncertainty.
- Advantages of multisensor integration.

**12.2 Common sensor technologies**

- Accelerometer.
- Gyroscope.
- Magnetometer.
- GPS.
- Ultrasonic sensors.
- LiDAR.
- Cameras and environmental sensors.

**12.3 Sensor calibration and alignment**

- Sensor bias and offsets.
- Scale-factor correction.
- Coordinate systems.
- Sensor orientation.
- Measurement units.
- Sensor cross-calibration.

**12.4 Temporal synchronisation**

- Different sampling frequencies.
- Time-stamp alignment.
- Sensor communication latency.
- Interpolation and resampling.
- Missing and asynchronous measurements.

**12.5 Levels of sensor fusion**

- Data-level fusion.
- Feature-level fusion.
- Decision-level fusion.
- Centralised and distributed fusion.
- Advantages and limitations of each approach.

**12.6 Mathematical approaches to sensor fusion**

- Simple averaging.
- Weighted averaging.
- Uncertainty-based weighting.
- Complementary filtering.
- Kalman filter-based sensor fusion.

**12.7 Orientation and motion estimation**

- Accelerometer measurements.
- Gyroscope measurements.
- Gyroscope drift.
- Accelerometer sensitivity to dynamic motion.
- Roll, pitch and yaw concepts.
- Combining sensor strengths.

**12.8 Sensor fusion reliability**

- Conflicting measurements.
- Faulty sensor detection.
- Missing sensor measurements.
- Redundant sensing.
- Confidence and uncertainty.
- Robustness to sensor failures.

**12.9 Applications**

- Autonomous robotics.
- Drone navigation.
- Intelligent vehicles.
- Wearable motion tracking.
- Smart agricultural monitoring.
- Automated industrial systems.

### **Lesson plan**

| Duration    | Learning activity                              |
| ----------- | ---------------------------------------------- |
| 10 min      | Limitations of individual sensors              |
| 20 min      | Sensor technologies and characteristics        |
| 20 min      | Calibration and synchronisation                |
| 10 min      | Break                                          |
| 25 min      | Fusion levels and common fusion algorithms     |
| 25 min      | Motor alignment and orientation examples |
| 10 min      | Assessment                                     |
| **120 min** |                                                |

### **In-class activity**

For a second example, provide accelerometer and gyroscope orientation estimates with different noise and drift characteristics. Students compare the measurements and propose a complementary or Kalman-based fusion strategy.


Use the Part 10 delay to align the recordings. For a positive delay, shift the acoustic recording earlier. Compare the Part 11 annotations on the aligned timeline and decide whether both sensors support the same event. Explain any disagreement and consider how window length affects timing precision.

# **Module 5 — Interpret and Predict**

## **Part 13 — Machine Learning and Deep Learning for Signal Classification and Pattern Recognition**

### **Learning outcomes**

1. Describe the workflow from signal acquisition to classification.
2. Classify a segment using labelled examples and interpret unlabelled clusters.
3. Explain how processing choices affect the patterns a neural network can recognise.

### **Detailed subtopics**

**13.1 Introduction to signal classification**

- Compare normal operation, sustained vibration and intermittent impacts.

**13.2 Signal classification workflow**

- Review preprocessing and segmentation. Select two informative features and scale them consistently for distance comparisons.

**13.3 Supervised learning**

- Use K-nearest neighbours to assign a class by majority vote among nearby labelled examples.

**13.4 Unsupervised learning**

- Hide the labels and examine a prepared K-means grouping. Consider whether speed or load explains the clusters.

**13.5 Deep learning for signal processing**

- Compare a 1D convolutional neural network (CNN) using a waveform with a 2D CNN using its spectrogram.

### **Lesson plan**

| Duration | Learning activity |
| --- | --- |
| 15 min | Signal classes and workflow |
| 20 min | Feature selection and scatterplots |
| 20 min | Supervised learning with K-nearest neighbours |
| 10 min | Break |
| 20 min | Unsupervised learning with K-means |
| 25 min | Waveform and spectrogram CNN examples |
| 10 min | Assessment |
| **120 min** | |

### **In-class activity**

Use RMS and crest factor from Part 5, harmonic amplitudes from Part 6 and burst duration from Part 11. Choose two features, classify a new recording on a scatterplot and compare the labelled groups with unlabelled clusters. Use prepared model outputs to explain how smoothing or a change in spectrogram window length could obscure a burst.

## **Part 14 — Time-Series Forecasting and Predictive Monitoring**

### **Learning outcomes**

1. Identify trends and changes in operating conditions.
2. Forecast the next reading using recent measurements.
3. Compare forecast errors and explain uncertainty in early warnings.

### **Detailed subtopics**

**14.1 Forecasting a signal feature**

- Track RMS vibration at regular intervals. Identify trends, seasonality and temporary spikes.

**14.2 Forecasting methods**

- Last observation, moving average and exponential smoothing.
- Effects of window length and smoothing weight.

**14.3 Predictive monitoring**

- Mean absolute error and root mean square error.
- Forecast uncertainty and warning thresholds under changing loads.

### **Lesson plan**

| Duration | Learning activity |
| --- | --- |
| 10 min | Monitoring vibration over time |
| 20 min | Trends and operating changes |
| 25 min | Last-value and moving average forecasts |
| 10 min | Break |
| 20 min | Exponential smoothing |
| 25 min | Forecast errors and warning thresholds |
| 10 min | Assessment |
| **120 min** | |

### **In-class activity**

Provide chronological motor RMS readings and a warning threshold. Students forecast the next value using each method before revealing the actual reading. Repeat across several intervals, compare errors and explain how a change in load affects confidence in the warning.

# **Summary of the overall course**

## **1. Course learning progression**

Parts 1–3

**Module 1 — Acquire and Represent**

Signal fundamentals, sampling and digital images

Parts 4–7
**Module 2 — Clean, Analyse and Filter**

Preprocessing, time-series features, frequency analysis and digital filtering

Parts 8–9
**Module 3 — Estimate and Adapt**

Kalman filtering and adaptive signal processing

Parts 10–12
**Module 4 — Detect and Integrate**

Correlation, time-frequency analysis and sensor fusion

Parts 13–14
**Module 5 — Interpret and Predict**

Machine learning, deep learning and forecasting

Integrated application domains

IoT

Intelligent sensors

Robotics

AI

Automated monitoring

## **2. Distribution of contact hours**

Acquire and Represent

6 hours

Clean, Analyse and Filter

8 hours

Estimate and Adapt

4 hours

Detect and Integrate

6 hours

Interpret and Predict

4 hours

Lecture parts

# **14**

Contact hours

# **28**

Learning outcomes

# **42**

## **3. Essential questions students should answer each part**

| Part | Topic                             | Essential question                                                                      |
| ---- | --------------------------------- | --------------------------------------------------------------------------------------- |
| 1    | Introduction                      | What is a signal and how can its information be utilised?                               |
| 2    | Sampling                          | How can physical signals be represented digitally without losing important information? |
| 3    | Digital images                    | How are visual and multidimensional signals represented digitally?                      |
| 4    | Preprocessing                     | How can unreliable signal measurements be corrected?                                    |
| 5 | Time-series features | How do vibration level and peak behaviour differ? |
| 6 | FFT | Which frequencies and harmonics are present? |
| 7 | FIR and IIR | Which filter preserves the signal of interest? |
| 8 | Kalman filter | How can we estimate a state from uncertain observations? |
| 9 | Adaptive filtering | How can filtering adjust to changing noise? |
| 10 | Correlation | How far apart are the vibration and acoustic events? |
| 11 | Time-frequency analysis | When does the burst occur in each recording? |
| 12 | Sensor fusion | Do the aligned recordings support the same event? |
| 13 | Machine learning and deep learning | Which patterns distinguish signal classes? |
| 14 | Forecasting | How reliably can we predict the next reading? |

## **4. Recommended teaching approaches without programming**

| Teaching method              | Purpose                                                            |
| ---------------------------- | ------------------------------------------------------------------ |
| Interactive HTML simulations | Demonstrate changes in signal processing parameters in real time   |
| Graphical demonstrations     | Compare signal behaviour before and after processing               |
| Microsoft Excel              | Perform simple numerical calculations and visualise signals        |
| Audacity                     | Demonstrate acoustic signals, spectra and digital filtering        |
| Fiji / ImageJ                | Demonstrate digital image representation and analysis              |
| Orange Data Mining           | Demonstrate visual machine learning and classification workflows   |
| Prepared real-world datasets | Interpret environmental, robotic and industrial sensor signals     |
| Case-based learning          | Select suitable signal processing techniques for specific problems |
| Comparative analysis         | Evaluate advantages, limitations and trade-offs between methods    |

Interactive simulations should be prepared beforehand so that students can manipulate parameters without writing code.

## **5. Recommended mathematical coverage**

To maintain academic depth without excessive mathematical derivation:

| Mathematical concept                   | Coverage                                 |
| -------------------------------------- | ---------------------------------------- |
| Amplitude, frequency and phase         | Essential                                |
| Sampling theorem                       | Essential                                |
| Signal-to-noise ratio                  | Essential                                |
| Bit depth and quantisation             | Essential                                |
| Mean, variance and standard deviation  | Essential                                |
| Fourier Transform                      | Conceptual                               |
| Frequency resolution                   | Essential                                |
| Convolution                            | Basic weighted-summation examples        |
| FIR and IIR difference equations       | Basic                                    |
| Z-transform                            | Optional supplementary material          |
| Pole-zero analysis                     | Optional supplementary material          |
| Kalman filter equations                | Basic scalar numerical examples          |
| Matrix-based state-space models        | Conceptual                               |
| LMS coefficient update                 | Conceptual and simple numerical examples |
| Correlation calculations               | Basic                                    |
| Wavelet transform                      | Conceptual                               |
| PCA eigenvector derivation             | Not required                             |
| Feature scaling and distance | Basic calculations |
| CNN input representations | Conceptual |
| Forecasting metrics                   | Essential                                |

## **6. Recommended scope adjustments**

Although the plan provides detailed subtopics, covering every technique in equal depth within 120 minutes would be unrealistic. I suggest prioritising the following core methods and treating the remaining techniques as supplementary exposure.

| Part | Core methods                                             | Supplementary exposure             |
| ---- | -------------------------------------------------------- | ---------------------------------- |
| 5 | RMS, crest factor, skewness and kurtosis | Entropy and Hjorth parameters |
| 6    | FFT, spectral interpretation, windowing                  | Fourier series derivation          |
| 7    | Moving average, FIR, IIR and frequency-selective filters | Advanced filter design             |
| 8    | Classical Kalman filter                                  | EKF and UKF                        |
| 9    | LMS and adaptive noise cancellation                      | NLMS and RLS                       |
| 10    | Autocorrelation, cross-correlation and peak detection    | Advanced template matching         |
| 11   | STFT, CWT and DWT                                        | Advanced wavelet denoising         |
| 12   | Weighted averaging and complementary filtering           | Advanced multisensor architectures |
| 13 | Feature selection, K-nearest neighbours, K-means and CNNs | PCA |
| 14 | Last observation, moving average and exponential smoothing | ARIMA concepts |

**My recommendation:** Retain this 14-part structure, with the main emphasis on understanding why a particular signal processing technique is needed, how it works, when it should be selected, and how its performance can be evaluated.

This maintains the identity of a Digital Signal Processing subject while making it relevant to modern intelligent systems, without requiring students to learn Python or other programming languages.