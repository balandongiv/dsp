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
| 15 min      | Comparison with FIR and IIR filters                   |
| 40 min      | State estimation and system models                    |
| 40 min      | Noise and uncertainty concepts                        |
| 45 min      | Kalman prediction–correction algorithm                |
| 40 min      | Interactive parameter demonstrations and case studies |
| **180 min** |                                                       |

**Scope:** A simple one-dimensional Kalman filter can be introduced using numerical examples. Matrix-based derivations and nonlinear Kalman algorithms are introductory only.
