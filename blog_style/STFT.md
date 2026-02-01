# Time–Frequency Analysis with STFT

**Spectrograms & non-stationary signals — application-first, blog-style, ~40 minutes**

> **Audience**: readers who already understand FFT/PSD basics but get confused when signals *change over time*.
> **Promise**: no derivations. We’ll focus on **when FFT fails**, **why STFT exists**, **how to read spectrograms**, and **how to tune parameters without math anxiety**.

---

## 0) How to read this lecture (2 minutes)

Read it like a blog. Pause at **Stop & Try** sections to turn it into a ~40-minute class.

**Math-background check:**
If a reader is okay with:

* “Signals change over time”
* “We look at short chunks instead of everything at once”
* “There is a tradeoff between time detail and frequency detail”

…then they can understand STFT.

---

## 1) Why FFT and PSD are not enough (4 minutes)

FFT and PSD answer questions like:

* *What frequencies are present overall?*
* *How much power lives at each frequency (on average)?*

But many real signals are **non-stationary**:

* Speech (phonemes change every few tens of milliseconds)
* Music (notes start, stop, slide)
* Machine startup/shutdown
* Chirps, sweeps, impacts
* Biomedical signals (EEG bursts, heartbeats)

If you compute:

* **One FFT** → you lose *when* things happen
* **One PSD** → you get long-term averages only

**Key problem:**

> Frequency content changes with time, and FFT smears everything together.

So we need a way to answer:

> “Which frequencies were present **at what time**?”

That’s exactly what **STFT** does.

---

## 2) The core idea of STFT (no math) (6 minutes)

### 2.1 The simplest possible explanation

STFT = **FFT applied repeatedly to short, overlapping time windows**

Instead of:

* FFT of the entire signal

We do:

1. Take a short chunk
2. Window it
3. Compute FFT
4. Slide forward a bit
5. Repeat

Then we stack all those FFTs over time.

### 2.2 What you get: a spectrogram

A **spectrogram** is just a picture:

* **x-axis** → time
* **y-axis** → frequency
* **color** → magnitude or power

Dark / bright regions show where energy appears.

![Image](https://ssp-iiith.vlabs.ac.in/exp/spectrographic-analysis/images/wbnb.png)

![Image](https://www.researchgate.net/publication/355681930/figure/fig1/AS%3A1184342059565056%401659380559505/Examples-of-spectrograms-obtained-from-a-different-music-genres-3.ppm)

![Image](https://www.researchgate.net/publication/221926243/figure/fig5/AS%3A670366561218569%401536839251598/Spectrogram-representation-of-the-chirp.png)

![Image](https://www.rose-hulman.edu/dspfirst/visible3/chapters/03spect/demosLV/spectrog/chirps/chirp2f.jpg)

**Teaching line:**

> “An FFT is a photo. A spectrogram is a movie.”

---

## 3) Stationary vs non-stationary signals (5 minutes)

### Stationary (FFT/PSD is enough)

* Constant-speed motor
* White noise
* Continuous sine wave

Frequency content doesn’t change much with time.

### Non-stationary (STFT is needed)

* Speech
* Music
* Faults appearing intermittently
* Transients, impacts, chirps

**Rule of thumb:**

* If you care *when* something happens → use STFT.

---

## 4) The time–frequency tradeoff (the big concept) (8 minutes)

This is the most important idea in STFT — and we’ll explain it intuitively.

### 4.1 Window length is everything

STFT uses a **window length** (number of samples per chunk).

That choice controls a tradeoff:

| Short window              | Long window                       |
| ------------------------- | --------------------------------- |
| Good time resolution      | Good frequency resolution         |
| Poor frequency resolution | Poor time resolution              |
| Can see fast events       | Can distinguish close frequencies |

You **cannot** have both at the same time.

**Teaching analogy:**

> “You can zoom in on *when* something happens, or zoom in on *what frequency* it is — but not both perfectly.”

### 4.2 Practical examples

* Speech:

    * Short windows (20–40 ms)
    * Need to see rapid changes
* Musical notes:

    * Longer windows
    * Need pitch precision
* Machine transients:

    * Short windows to catch impacts
* Power-line hum tracking:

    * Longer windows to resolve 50 vs 60 Hz clearly

---

### Stop & Try #1 (5 minutes)

Ask learners:

> You want to analyze a hammer удар (impact) on a metal plate.
> Would you choose a **short** or **long** STFT window?

Expected reasoning:

* Short → impact is brief
* Frequency resolution matters less than timing

If they can reason this out, they *get* STFT.

---

## 5) Overlap and windows (why spectrograms look smooth) (6 minutes)

### 5.1 Why overlap matters

If you slide windows with no overlap:

* Spectrogram looks blocky
* Events can be missed between windows

Typical overlap:

* **50%** (very common)
* **75%** (smoother, more computation)

**Key idea:**
Overlap improves **time continuity**, not frequency resolution.

### 5.2 Window choice (keep it simple)

Just like FFT and Welch:

* **Hann window** is the safest default
* Reduces edge artifacts
* Works well with overlap

Unless you have a strong reason:

> Use Hann and move on.

---

## 6) A minimal STFT / spectrogram code demo (Python) (8 minutes)

This is exactly what you’d show live in class.

```python
import numpy as np
from scipy import signal

def compute_spectrogram(x, fs, nperseg=1024, noverlap=512):
    """
    Compute STFT-based spectrogram.
    Returns time, frequency, and magnitude spectrogram.
    """
    freqs, times, Sxx = signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
        mode="magnitude"
    )
    return times, freqs, Sxx
```

**Teaching narration (no math):**

* `nperseg` → window length (time vs frequency tradeoff)
* `noverlap` → smoothness in time
* Output is a 2D array: frequency × time

To visualize:

```python
import matplotlib.pyplot as plt

plt.pcolormesh(times, freqs, Sxx, shading="gouraud")
plt.ylabel("Frequency (Hz)")
plt.xlabel("Time (s)")
plt.title("Spectrogram")
plt.colorbar(label="Magnitude")
plt.show()
```

**Math-background check:**
If someone understands this as “sliding FFT + color plot,” they’re fine.

---

## 7) How to *read* a spectrogram (very important) (7 minutes)

### 7.1 Visual patterns and what they mean

* **Horizontal lines** → steady tones (constant frequency)
* **Vertical lines** → impulses / transients
* **Slanted lines** → chirps or frequency sweeps
* **Cloudy regions** → noise
* **Periodic bursts** → repeating events

### 7.2 Common interpretation mistakes

* Bright ≠ important (depends on scaling)
* Absence of color ≠ no signal (may be below color scale)
* Smearing may be window choice, not physics

**Teaching tip:**
Always show the *same signal* with:

* short window
* long window
  to demonstrate tradeoffs visually.

---

### Stop & Try #2 (5 minutes)

Show learners a spectrogram and ask:

1. Where are steady frequencies?
2. Where are transients?
3. Is frequency changing with time?

No equations needed — just pattern recognition.

---

## 8) STFT vs PSD vs FFT (when to use what) (5 minutes)

| Tool               | Best for                            |
| ------------------ | ----------------------------------- |
| FFT                | Single snapshot, stationary signals |
| PSD (Welch)        | Average power distribution          |
| STFT / Spectrogram | Time-varying frequency content      |

**Key insight:**
STFT does **not** replace PSD — it answers a *different question*.

---

## 9) Common mistakes & diagnostics (7 minutes)

### Mistake 1: Window too long → smeared events

Fast changes disappear.

**Fix:** shorten window.

### Mistake 2: Window too short → blurry frequencies

Close tones merge.

**Fix:** lengthen window.

### Mistake 3: Forgetting overlap

Spectrogram looks blocky.

**Fix:** 50–75% overlap.

### Mistake 4: Over-interpreting colors

Colormap exaggerates small differences.

**Fix:** adjust scale or view in dB.

### Mistake 5: Expecting perfect time–frequency precision

This violates fundamental limits.

**Fix:** accept the tradeoff; choose what matters more.

---

## 10) Application mini-modules (pick 2–3) (8–10 minutes)

### Module A — Speech & audio

* See phonemes, harmonics, formants
* Track pitch changes over time

### Module B — Machine diagnostics

* Detect transient faults
* Track speed-dependent frequency shifts
* See impacts hidden in time signals

### Module C — Chirps & radar/sonar

* Slanted lines reveal sweep rates
* STFT is the baseline before more advanced tools

### Module D — Biomedical signals

* EEG bursts
* Time-localized rhythms
* Event-related activity

---

## 11) Practical cheat sheet (4 minutes)

### Starting values (very safe defaults)

* Window: **Hann**
* Window length:

    * Audio/speech: 20–40 ms
    * Sensors/machines: start with 1024 samples
* Overlap: **50%**

### Design mindset

* Ask first: *Do I care more about time or frequency?*
* Tune window length accordingly
* Validate visually

---

## 12) Wrap-up: what learners should remember (2 minutes)

1. STFT = sliding FFTs over time.
2. Spectrograms show **when** frequencies occur.
3. Window length controls the time–frequency tradeoff.
4. Overlap improves smoothness, not resolution.
5. STFT is essential for non-stationary signals.

---

# Final check (as you requested)

**Do you think a reader with no strong mathematical background can understand this STFT framework as written?**

If any part feels too abstract (especially the time–frequency tradeoff), tell me which section and I’ll rewrite it using an even stronger everyday analogy (camera zoom, microscope vs stopwatch, or music notation).
