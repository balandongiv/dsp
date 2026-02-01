# Kalman Filtering & Sensor Fusion

**Application-first, blog-style, ~40 minutes**
*(Smoothing, tracking, and combining sensors without heavy math)*

> **Audience**: you’ve used moving averages, maybe FFT/PSD, and now you’re dealing with **noisy sensors** and want **clean estimates** (position, velocity, temperature, angle, etc.) in real time.
> **Promise**: no derivations. Just the *mental model*, the *knobs you tune*, how to *debug when it lies*, and practical code you can adapt.

![Image](https://www.researchgate.net/publication/360863930/figure/fig4/AS%3A11431281167718768%401686743511037/Kalman-filter-prediction-update-model.ppm)

![Image](https://www.researchgate.net/publication/352280093/figure/fig2/AS%3A1034528021811200%401623662109535/Sensor-fusion-of-IMU-magnetometer-and-RTK-GPS.ppm)

![Image](https://serokell.io/files/al/alkzcxm.AD_4nXcpo5Iw7ND5gYzxS1K-sSIeOFJQYm1zu4OQ1LbeuOBoNowT2NgL-TdRzPjnu-yvB19_qG24Ot7rqlkm_HvSUqGKHXU6RWV3DGHpuhvo-__i6AeQv9SLxpxHu2ekN6ozcjL8WGRu)

![Image](https://images.squarespace-cdn.com/content/v1/5b2d76525cfd790c4a218093/1608502019200-SCOZXGEPES1W86052M39/linear_kalman_filter_math.png)

---

## 0) One-minute motivation: why Kalman exists

If you’ve ever thought:

* “My accelerometer is noisy, my gyro drifts, and GPS is slow… how do I combine them?”
* “A moving average smooths noise but adds lag.”
* “I need *real-time* estimates, not just offline filtering.”

…you’re in Kalman territory.

**Kalman filtering is basically a smart compromise** between:

* what your **model** predicts should happen, and
* what your **sensor** says happened.

And it keeps track of **how confident** it should be in each.

---

## 1) The problem Kalman solves (in plain language)

Real-world sensors are messy:

* noise (random jitter)
* bias (systematic offset)
* drift (slow changes)
* missing data / dropouts
* latency (slow updates)
* different sampling rates

If you only trust sensors:

* your estimate is noisy and jumpy

If you only trust a model:

* your estimate drifts and becomes fantasy

**Kalman filter** is the middle path:

> “Predict using the model, then correct using the measurement—weighted by trust.”

---

## 2) The core idea in one picture: “predict → update”

A Kalman filter loops forever:

### Step A: Predict (model)

* “Given my last estimate, what do I expect now?”
* “How uncertain should I be after predicting?”

### Step B: Update (measurement)

* “New sensor reading arrived—how should I adjust?”
* “How much should I trust it?”

This is not “AI magic”—it’s an **accountant of uncertainty**.

**Math-background check:**
So far: no equations. Does “predict then correct” feel understandable to a reader with weak math? If yes, we’re good.

---

## 3) What you need to run a Kalman filter (inputs, not derivations)

You need four ingredients:

### 3.1 A state (what you want to estimate)

Examples:

* temperature and drift
* position and velocity
* angle and gyro bias
* tank level and inflow rate

This is your best guess of the hidden “true” situation.

### 3.2 A process model (how the state evolves)

Examples:

* constant velocity: position changes by velocity
* slow drift: bias changes slowly
* random walk: value meanders gradually

You don’t need a perfect model—just a reasonable one.

### 3.3 Measurements (what sensors observe)

Sensors rarely measure your full state directly.

* GPS measures position (not velocity precisely)
* gyro measures angular rate (not angle directly)
* thermometer measures temp but with noise/lag

### 3.4 Uncertainty settings (the two famous knobs)

* **Process noise (Q):** how much you distrust your model
  (“Reality changes in ways my model doesn’t capture.”)
* **Measurement noise (R):** how much you distrust the sensor
  (“This sensor is noisy or unreliable.”)

If you remember only one thing:

> **Q controls responsiveness to unmodeled motion; R controls trust in sensor readings.**

---

## 4) A practical intuition: Kalman is an adaptive smoothing filter

A moving average has fixed behavior: it always smooths the same way.

Kalman does something smarter:

* If the sensor becomes noisy → it leans more on the model
* If the model is surprised → it leans more on the sensor
* If there’s a dropout → it can coast on prediction

This is why it’s so common in:

* robotics
* navigation
* industrial monitoring
* tracking and control

---

## 5) Sensor fusion: why “two bad sensors” can make one good estimate

Sensor fusion is often about **complementary strengths**:

Example: estimating angle for a drone or robot:

* **Gyro**: smooth short-term changes, but drifts long-term
* **Accelerometer**: stable long-term reference (gravity direction), but noisy and disturbed during motion

Kalman fuses them by:

* using gyro in the prediction step (great short-term)
* using accelerometer to correct drift (great long-term)

**Teaching line:**

> “One sensor is good at the fast stuff, the other is good at the slow truth.”

---

## 6) A concrete “Stop & Try” (5 minutes)

Imagine a factory cart tracked by two sensors:

* wheel encoder (smooth, but slips sometimes)
* visual marker camera (accurate, but updates slowly)

Ask:

1. Which should dominate short-term motion? (encoder)
2. Which should correct long-term drift? (camera)
3. What happens during camera dropout? (coast on encoder + increased uncertainty)

If a student can answer that, they understand Kalman fusion conceptually.

---

## 7) The Kalman tuning playbook (the part practitioners need)

### 7.1 Start by estimating measurement noise (R)

Do this first because it’s easiest.

**Practical method:**

* Keep the system as steady as possible (no real motion)
* Record sensor output for ~30–60 seconds
* The “spread” you see is measurement noise

If you don’t want math:

* Larger jitter → larger R
* Smaller jitter → smaller R

### 7.2 Set process noise (Q) based on how wrong your model can be

Q is your “humility knob.”

* If your system can accelerate unpredictably, slip, bump, or be disturbed → increase Q
* If it moves smoothly and predictably → decrease Q

### 7.3 What “too small / too large” looks like

**R too small (over-trust sensor):**

* estimate follows noisy sensor too closely
* jittery output

**R too large (under-trust sensor):**

* estimate ignores sensor
* drifts or lags behind real changes

**Q too small (over-trust model):**

* filter is sluggish
* misses real changes, looks “overconfident”
* can drift if model is wrong

**Q too large (under-trust model):**

* filter becomes twitchy
* estimate becomes too reactive

**Best practice:** tune with plots:

* sensor reading vs estimate
* innovation (explained below)

---

## 8) Diagnostics: how to tell if your Kalman filter is lying (without advanced math)

### 8.1 Innovation / residual (the “surprise meter”)

Innovation is basically:

> “Sensor reading minus what I expected the sensor to read.”

If innovation is:

* small and random → filter is consistent
* large and structured → model mismatch, wrong Q/R, bias, or timing issues

### 8.2 Common real-world failure modes

* **Time misalignment** between sensors (GPS arrives late)
* **Wrong units** (degrees vs radians, m/s vs km/h)
* **Sensor saturation** (clipping)
* **Nonlinearity** (angles wrap around; sensor measures something nonlinear)
* **Bias drift not modeled** (gyro bias changes but your state doesn’t include it)

**Practical fix pattern:**
When things go wrong, don’t “try random Q/R.”
First ask: **is the model missing a state?** (like bias)

---

## 9) Minimal Kalman filter example: smoothing + tracking (Python)

This is a **constant-velocity tracker**. It estimates:

* position
* velocity
  from noisy position measurements (like a camera or GPS).

No derivations—just a working template.

```python
import numpy as np

class KalmanCV1D:
    """
    1D constant-velocity Kalman filter.
    State: [position, velocity]
    Measurement: position
    """
    def __init__(self, dt, process_var, meas_var):
        self.dt = dt

        # State estimate
        self.x = np.zeros((2, 1))  # [pos, vel]

        # Covariance (uncertainty)
        self.P = np.eye(2) * 1.0

        # Motion model
        self.F = np.array([[1.0, dt],
                           [0.0, 1.0]])

        # Measurement model (we measure position only)
        self.H = np.array([[1.0, 0.0]])

        # Noise settings
        # process_var: how much acceleration / unmodeled motion we expect
        self.Q = np.array([[dt**4/4, dt**3/2],
                           [dt**3/2, dt**2]]) * process_var

        # meas_var: how noisy the position sensor is
        self.R = np.array([[meas_var]])

        self.I = np.eye(2)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z):
        z = np.array([[z]])  # measurement

        # Innovation (surprise)
        y = z - (self.H @ self.x)

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain (how much to trust measurement)
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Update state and covariance
        self.x = self.x + K @ y
        self.P = (self.I - K @ self.H) @ self.P

        return self.x.copy(), float(y)
```

### How to use this in class

* Feed in noisy position measurements at `dt`
* Plot:

    * raw measurements
    * estimated position
    * estimated velocity
    * innovation over time

**What students should observe:**

* estimate is smoother than measurements
* velocity emerges even if you never measured it directly
* tuning `process_var` (Q) changes responsiveness

---

## 10) Sensor fusion example pattern (what changes from the simple case)

In fusion problems, you typically have:

* multiple sensors updating at different rates
* different measurement models

**Practical implementation trick:**

* Keep one prediction loop at the fastest rate
* Whenever a sensor measurement arrives, run an update step with that sensor’s H and R

Example: GPS (slow) + IMU (fast)

* predict at IMU rate
* update when GPS arrives

This is the industrial reality: sensors don’t arrive neatly.

---

## 11) “Which Kalman should I use?” (the practical map)

### Standard Kalman filter

Use when relationships are roughly linear:

* position/velocity tracking
* smoothing
* many industrial measurement chains

### EKF (Extended Kalman Filter)

Use when your measurement model is nonlinear:

* angles, bearings, range sensors
* systems with trig functions

### UKF (Unscented Kalman Filter)

Use when EKF tuning is painful:

* nonlinear systems where linearization is fragile

### Particle filters

Use when noise is weird (non-Gaussian) or multiple hypotheses exist:

* ambiguous tracking
* multimodal estimates

**Teaching line:**

> “Start with the simplest Kalman that fits. Complexity is expensive.”

---

## 12) Common “lab-style” demos (great for a 40-minute lecture)

1. **Noisy temperature sensor smoothing**

* Model: temperature changes slowly
* Show reduction of jitter without huge lag

2. **Position + velocity from noisy position**

* Constant velocity model
* Show velocity estimate “appears”

3. **Gyro + accelerometer angle fusion**

* Prediction from gyro integration
* Correction from accelerometer tilt estimate
* Show drift correction

4. **Dropout test**

* Remove measurements for 5 seconds
* Show uncertainty grows and estimate coasts

These demos teach the real lesson:

> Kalman is as much about *uncertainty behavior* as the estimate itself.

---

## 13) Practical cheat sheet (what to remember)

* Kalman filter = **predict + correct**
* Sensor fusion = **combine complementary sensors**
* Tune **R** from stationary noise tests
* Tune **Q** from “how wrong can my model be?”
* Debug with **innovation** (surprise) and sanity checks (timing, units, bias)

---

## Final check (as you requested)

**Do you think a reader with no strong mathematical background can understand this Kalman filtering & sensor fusion write-up as written?**

If anything feels too abstract (especially **Q/R** or “state”), tell me which section and I’ll rewrite it using a more everyday analogy (thermostat + noisy thermometer, or “dead reckoning + occasional map checks”).
