# IIR filter design class lecture framework (blog-style, application-first, ~40 minutes with mini activities)

> **Audience**: learners who can think in “signals + noise + goals,” but don’t want heavy math.
> **Promise**: no derivations. We’ll cover just enough theory to make good design decisions, then focus on **how to choose, design, and validate IIR filters in practice**.

---

## 0) How to use this “lecture blog” (2 minutes)

Read straight through, and pause at the “Stop & Try” sections. That turns this into a **~40 minute lesson**.

**Math-background check (quick self-test):**
A reader with minimal math should still be fine if they can accept:

* “A filter shapes a signal by reducing some frequencies and keeping others.”
* “IIR filters use feedback, which is powerful but can misbehave if designed poorly.”
* “We can trust proven design methods from libraries (Butterworth/Chebyshev/Elliptic).”

If that’s okay, they can learn IIR design.

---

## 1) Why IIR filters matter (4 minutes)

You want to remove noise, smooth data, isolate a band, or prevent aliasing. Filters are the workhorse.

So why IIR specifically?

**IIR (Infinite Impulse Response)** filters are popular because:

* They can achieve **sharp frequency separation** with **low computational cost**
* They’re widely used in **real-time** systems: audio EQ, sensor smoothing, control loops, biomedical signals, comms

**Typical applications**

* **Audio**: tone controls, equalizers, rumble removal (high-pass), hiss reduction (low-pass)
* **Wearables/biomed**: ECG baseline wander removal, EMG band-limiting
* **Sensors/IoT**: smoothing accelerometer/gyro, removing 50/60 Hz hum
* **Control**: conditioning measurements without excessive delay

**Big idea:**
IIR filters are efficient, but because they use **feedback**, they must be designed carefully to avoid instability or ugly artifacts.

---

## 1.5) Why not just use FIR for everything? (the motivation for IIR) (4 minutes)

FIR filters are a great default because they’re stable and can preserve waveform shape (linear phase).

But in real systems, FIR hits **practical limits** fast—especially when you need **sharp** filtering *and* you care about real-time performance.

### The 3 common “pain points” with FIR

1. **Too many taps for sharp specs**
   * If you want a narrow transition band (very sharp cutoff) or a deep stopband, FIR often needs **hundreds or thousands** of taps.

2. **Latency becomes unacceptable**
   * Linear-phase FIR has delay roughly proportional to tap count.
   * That delay can break:
     * real-time control loops (extra delay can destabilize)
     * live audio (latency feels “disconnected”)
     * interactive systems (AR/VR, musical instruments)

3. **CPU / power / memory cost gets real**
   * Each tap is a multiply-add per sample.
   * On small devices (wearables, microcontrollers), long FIR filters can be too expensive.

### What IIR gives you instead

IIR uses feedback, which lets you get **similar frequency selectivity** with a **much lower order** (fewer coefficients), which usually means:

* less computation
* less delay
* easier real-time deployment

**Tradeoff:** because feedback can ring or become unstable, we design IIR carefully and implement it safely (usually as biquads/SOS).

### A concrete “switch to IIR” example

You’re sampling an IMU at **200 Hz** and want to low-pass at **10 Hz**, but you need the filtered result with minimal lag for control.

* An FIR that’s “clean enough” might require a long filter → noticeable lag.
* A 2nd–4th order IIR (Butterworth) often gives you a useful smoothing effect with much less delay and compute.

### Stop & Try (1 minute)

Think of one filter you’ve used (or need). Circle the constraint that hurts you most:

* **I can’t afford latency**
* **I can’t afford CPU/power**
* **I need a very sharp cutoff / narrow notch**

If you circled any of those, that’s your motivation to learn IIR.

---

## 2) The tiny bit of theory you actually need (7 minutes)

### 2.1 What “IIR” really means (in plain words)

An IIR filter produces its output using:

* current and past **inputs**
* **and** past **outputs** (that’s the feedback part)

That feedback is what makes it powerful (steep response with low order), but also risky (it can ring, overshoot, or even blow up if unstable).

### 2.2 Filter types you’ll design

You’ll almost always start from a goal like:

* **Low-pass**: keep slow changes, remove fast noise (smoothing)
* **High-pass**: remove drift/baseline, keep rapid changes
* **Band-pass**: keep only a frequency band (e.g., heart rhythm band)
* **Notch (band-stop)**: remove a narrow interference (50/60 Hz hum)

### 2.3 The 4 specs that define most designs

When someone says “design a filter,” you typically need:

1. **Sampling rate** `fs`
2. **Cutoff frequency/frequencies** (Hz)
3. **How sharp** the transition should be
4. **How much ripple** (wiggle) is acceptable in the kept/removed regions

### 2.4 Phase/delay: what matters for your use case

IIR filters usually have **nonlinear phase**, which means they can:

* slightly distort waveform shapes (timing of different frequencies shifts)

In many applications (smoothing sensors, reducing hum), that’s acceptable.
In others (measurement, some audio tasks), you must be cautious.

**Rule of thumb (no math):**

* If you care mainly about “cleaner signal” and not exact waveform shape → IIR is often fine.
* If you need “shape preserved” → consider FIR or zero-phase processing (offline).

**Math-background check:**
Did this explain feedback + instability + phase without equations? If yes, good.

---

## 3) Meet the common IIR “families” (choose the right personality) (8 minutes)

Think of these as “filter styles” you pick based on priorities.

### 3.1 Butterworth: the smooth, safe default

* **Flat** in the passband (no ripple)
* Transition isn’t the sharpest, but very well-behaved
* Great for: general smoothing, basic low/high-pass

**Teaching line:**

> “When unsure, start with Butterworth.”

### 3.2 Chebyshev Type I: sharper, with passband ripple

* Sharper transition than Butterworth
* Ripple in the passband (kept region)

Great for: when you need sharper separation and can tolerate some passband variation.

### 3.3 Chebyshev Type II: ripple in stopband instead

* Passband is flat-ish
* Ripple appears in the stopband

Useful when you want a clean passband but can tolerate stopband quirks.

### 3.4 Elliptic (Cauer): the sharpest, but ripples on both sides

* Achieves steep transitions with low order
* Ripple in both passband and stopband (more “aggressive”)

Great for: tight constraints, limited CPU, narrow transitions.

### 3.5 Notch filters: the targeted remover

Designed to kill one narrow frequency (e.g., 50/60 Hz) while leaving nearby content.

**Caution:** Too narrow / too aggressive can cause ringing or weird behavior.

---

### Stop & Try #1 (4 minutes)

Ask learners to match scenarios to filter families:

1. “I want smooth sensor smoothing, no weird wiggles.” → (Butterworth)
2. “I must separate two close bands with minimal computation.” → (Elliptic)
3. “I want sharper than Butterworth but can accept small passband ripple.” → (Chebyshev I)

If they can do this, they’re “thinking like designers.”

---

## 4) The practical IIR design workflow (the real recipe) (10 minutes)

This is the high-value part.

### Step A — Define the job in plain language

Examples:

* “Remove high-frequency noise above 20 Hz from accelerometer data.”
* “Remove baseline drift below 0.5 Hz from ECG.”
* “Remove 50 Hz hum from audio.”

Translate that into:

* Filter type (LP/HP/BP/notch)
* Cutoff frequency/frequencies
* Acceptable distortion and latency

### Step B — Choose constraints: sharpness vs smoothness vs delay

* Sharper transition usually means **higher order** or more aggressive family
* Higher order can cause:

    * more ringing
    * more sensitivity to numeric issues
    * more phase distortion

### Step C — Start conservative

Use a safe starting point:

- Butterworth
- modest order (e.g., 2–4)
- realistic cutoff

Then evaluate. Don’t over-engineer the first attempt.

### Step D — Validate in 3 ways (don’t skip this)

1. **Frequency response**: does it cut what you intended?
2. **Step/impulse response**: does it ring or overshoot?
3. **Real signal test**: does it improve the data without adding artifacts?

### Step E — Implement safely: use second-order sections (SOS)

This is a practical “must know”:

> Implement IIR filters using **SOS (biquad sections)** rather than one big polynomial.

Why? It’s numerically stable and standard in real systems.

---

## 5) A minimal code demo (Python) for a live class (8 minutes)

This focuses on *use*, not math.

```python
import numpy as np
from scipy import signal

def design_lowpass_iir(fs, cutoff_hz, order=4, kind="butter"):
    """
    Returns a stable IIR low-pass filter in second-order sections (SOS) form.
    kind: "butter", "cheby1", "cheby2", "ellip"
    """
    nyq = fs / 2
    wn = cutoff_hz / nyq  # normalized cutoff (0..1)

    if kind == "butter":
        sos = signal.butter(order, wn, btype="lowpass", output="sos")
    elif kind == "cheby1":
        sos = signal.cheby1(order, rp=1, Wn=wn, btype="lowpass", output="sos")  # rp: passband ripple (dB)
    elif kind == "cheby2":
        sos = signal.cheby2(order, rs=40, Wn=wn, btype="lowpass", output="sos") # rs: stopband attenuation (dB)
    elif kind == "ellip":
        sos = signal.ellip(order, rp=1, rs=40, Wn=wn, btype="lowpass", output="sos")
    else:
        raise ValueError("Unknown kind")

    return sos

def apply_iir(sos, x):
    return signal.sosfilt(sos, x)
```

**Teaching narration (no math):**

* Normalize cutoff by Nyquist (`fs/2`) because design functions work in 0…1 scale.
* SOS output is the “safe” implementation format.
* Then you filter with `sosfilt`.

**If offline and you want shape-preserving filtering:**
Use zero-phase filtering (no phase distortion), but it is non-causal (not for real-time):

```python
def apply_zero_phase(sos, x):
    return signal.sosfiltfilt(sos, x)
```

**Math-background check:**
Can a learner understand “normalize by Nyquist” as “library expects relative frequency”? If not, just say:

* “The library wants cutoff as a fraction of max possible frequency.”

---

## 6) The 7 most common IIR mistakes (and quick fixes) (7 minutes)

### Mistake 1: Wrong cutoff because `fs` is wrong

**Fix:** confirm sampling rate before anything.

### Mistake 2: Setting cutoff too close to Nyquist

Designs get touchy near `fs/2`.

**Fix:** keep cutoff comfortably below Nyquist unless you know what you’re doing.

### Mistake 3: Not using SOS

Large-order direct-form filters can become unstable numerically.

**Fix:** always use SOS/biquads.

### Mistake 4: Overly high order “because sharper is better”

This often causes ringing or weird transients.

**Fix:** start low order; increase only if required.

### Mistake 5: Ignoring transient behavior

A filter can look great in frequency response but ring badly in time.

**Fix:** check step response and test on real data.

### Mistake 6: Filtering introduces delay and phase distortion

This can break control loops or distort waveform shapes.

**Fix:** if real-time control: keep order low and test stability. If offline: use `filtfilt`.

### Mistake 7: Notch too narrow/aggressive

Notches can ring and create artifacts near the notch.

**Fix:** keep Q reasonable; verify on real signals.

---

## 7) Application modules (pick 3–4 for your class) (10–12 minutes)

### Module A — Sensor smoothing (low-pass)

**Goal:** reduce jitter/noise while keeping motion trends.

Design approach:

* Butterworth, order 2–4
* cutoff = “fastest real motion you want to keep”
* validate: does it lag too much?

**Mini activity:**
Given a robot that moves up to 5 Hz motion, what cutoff might you start with?
(Answer: maybe 8–10 Hz depending on noise and lag tolerance.)

---

### Module B — Remove baseline drift in ECG (high-pass)

**Goal:** remove slow wander (breathing/motion) while keeping heart waveform.

Approach:

* High-pass, low cutoff (e.g., ~0.5 Hz is common in many contexts; exact depends on standards)
* Keep order modest to avoid waveform distortion
* consider offline zero-phase filtering if analyzing morphology

**Mini activity:**
What happens if your cutoff is too high?
(Answer: you distort the waveform and lose low-frequency content you might care about.)

---

### Module C — Kill 50/60 Hz hum (notch)

**Goal:** remove power-line interference without harming signal.

Approach:

* Notch centered at 50 or 60 Hz
* moderate bandwidth (not ultra-narrow unless necessary)
* check for ringing and for remaining harmonics (100/120 Hz)

**Mini activity:**
If you still see hum after a notch at 50 Hz, what else might you check?
(Answer: harmonics, grounding/shielding, or that your region is 60 Hz.)

---

### Module D — Audio tone shaping (low/high shelf via biquads)

**Goal:** simple bass/treble shaping and EQ.

Approach:

* Use biquad cookbook filters (implementation-focused)
* emphasize listening tests + frequency response plots
* avoid extreme gains that cause clipping or ringing

**Teaching note:**
EQ is a great place to show “IIR is everywhere” without deep math.

---

### Stop & Try #2 (5 minutes)

Pick ONE module and answer:

1. What do I want to keep?
2. What do I want to remove?
3. Is real-time required?
4. What’s my risk: delay, ringing, waveform distortion?

If learners can answer those, they can design responsibly.

---

## 8) Practical design cheat sheet (4 minutes)

### If you’re not sure

* Start with **Butterworth**, order **2–4**

### If transition must be sharper

* Try **Chebyshev I** (accept passband ripple)
* Or **Elliptic** (accept ripple both sides)

### If phase matters

* Real-time: keep order low, test carefully
* Offline analysis: use **zero-phase** (`filtfilt`) with SOS

### Implementation safety

* Prefer **SOS/biquads**
* Test with:

    * frequency response
    * step response
    * real data before/after

---

## 9) Wrap-up: what learners should remember (2 minutes)

1. IIR filters are efficient because they use **feedback**.
2. Design starts from **application specs**, not equations.
3. Choose a family (Butterworth/Chebyshev/Elliptic/notch) based on tradeoffs.
4. Always validate in time + frequency + real signal.
5. Implement as **SOS** to avoid numeric problems.

---

# One question for you (required by your instruction)

**Do you think a reader with no strong mathematical background can understand this framework as written?**
If any section feels too “engineering-y” (like SOS, ripple, Nyquist normalization), tell me which one and I’ll rewrite it in simpler language while keeping it practical and accurate.
