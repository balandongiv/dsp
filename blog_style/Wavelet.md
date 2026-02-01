# Wavelet Transform & Multiresolution Analysis

**Impulse and transient detection — application-first, blog-style, ~40 minutes**

> **Audience**: readers who already know FFT/STFT and feel frustrated when short impulses or sudden events “disappear” or look smeared.
> **Promise**: no derivations, no heavy math. We focus on **why wavelets exist**, **how to think about multiresolution**, and **how wavelets shine for impulses, edges, and transients**.

---

## 0) How to read this lecture (2 minutes)

Read it like a blog post. Pause at the **Stop & Try** sections to turn it into a ~40-minute class.

**Math-background check:**
If a reader is okay with:

* “Signals have slow parts and fast parts”
* “We want short windows for fast events and long windows for slow trends”
* “Different tools for different time scales”

…then wavelets are accessible.

---

## 1) Why STFT is still not enough (4 minutes)

STFT improved on FFT by answering:

> *Which frequencies exist at which times?*

But STFT has a built-in limitation:

* **One fixed window length for all frequencies**

This causes problems for signals that contain:

* **Short, sharp impulses** (clicks, impacts, spikes)
* **Slow oscillations** at the same time
* Events that span *very different time scales*

### Example problems

* Bearing fault impulses buried in vibration
* ECG spikes (QRS complexes)
* Network traffic bursts
* Crack events in materials
* Switching transients in power electronics

With STFT:

* Short window → good timing, poor low-frequency resolution
* Long window → good low-frequency resolution, impulses smear in time

**Key frustration:**

> “I want *short windows for fast events* and *long windows for slow events* — at the same time.”

That’s exactly what **wavelets** do.

---

## 2) The core idea of wavelets (no math) (6 minutes)

### 2.1 One sentence explanation

> **Wavelets analyze a signal at multiple time scales simultaneously.**

Instead of sliding **one fixed window** (STFT), wavelets use:

* **Short windows for high frequencies**
* **Long windows for low frequencies**

Automatically.

### 2.2 The microscope analogy

Think of wavelets as a **smart microscope**:

* Zoomed-out view → captures slow trends
* Zoomed-in view → captures sharp details

And you get *both* views at once.

### 2.3 What a “wavelet” actually is (intuitively)

A wavelet is:

* A **short waveform**
* That looks a bit like a pulse or wiggle
* It’s stretched (slow) or compressed (fast) to match signal features

We slide and scale this waveform across the signal and measure how well it matches.

**Math-background check:**
No equations so far — just “short vs long” and “zoom levels.” Good.

---

## 3) Multiresolution Analysis (MRA): the big idea (7 minutes)

### 3.1 What “multiresolution” means

Multiresolution analysis means:

* The signal is viewed at **different levels of detail**
* Each level captures a different frequency/time scale

At each level:

* You get **details** (fast changes)
* And a **coarse approximation** (slow trends)

### 3.2 The pyramid view

Wavelet decomposition builds a pyramid:

* Top: very slow trends (low frequency, long time scale)
* Middle: medium-speed variations
* Bottom: sharp transients and impulses

Each level answers:

> “What changed at *this* time scale?”

![Image](https://www.researchgate.net/publication/323650985/figure/fig2/AS%3A664561111818243%401535455124945/Multi-resolution-wavelet-decomposition-The-block-diagram-of-two-channel-four-level.png)

![Image](https://media.springernature.com/m685/springer-static/image/art%3A10.1038%2Fs43588-021-00183-z/MediaObjects/43588_2021_183_Fig1_HTML.png)

![Image](https://www.researchgate.net/publication/231018427/figure/fig8/AS%3A300560197668870%401448670543353/Wavelet-scalogram-of-the-pump-probe-signal-for-unaligned-D-2.png)

![Image](https://www.researchgate.net/publication/319022552/figure/fig4/AS%3A563740764536837%401511417680384/Continuous-wavelet-transform-CWT-scalogram-of-the-signal-before-applying-ART-The.png)

### 3.3 Why this is powerful for transients

Impulses:

* Are very short in time
* Spread across many frequencies

FFT/STFT struggle because:

* They’re frequency-centric

Wavelets succeed because:

* They’re **time-localized**
* Designed to catch abrupt changes

---

### Stop & Try #1 (5 minutes)

Ask learners:

> A signal contains a slow sinusoid *and* occasional sharp spikes.
> Which tool would struggle more: FFT, STFT, or wavelets?

Expected reasoning:

* FFT → loses timing
* STFT → compromises between windows
* Wavelets → naturally separate slow + fast

If they answer that, they *get* the motivation.

---

## 4) Continuous vs Discrete Wavelet Transform (practical view) (6 minutes)

We won’t derive anything — just usage mindset.

### 4.1 Continuous Wavelet Transform (CWT)

* Produces a **scalogram** (similar to a spectrogram)
* Very visual and intuitive
* Great for:

    * exploring signals
    * impulse detection
    * fault diagnostics

Think of CWT as:

> “A wavelet-based spectrogram with adaptive resolution.”

### 4.2 Discrete Wavelet Transform (DWT)

* Produces **levels of coefficients**
* Efficient and compact
* Often used for:

    * denoising
    * compression
    * feature extraction

Think of DWT as:

> “A filter bank that splits the signal into detail layers.”

**Rule of thumb:**

* Want visualization and intuition → CWT
* Want features and algorithms → DWT

---

## 5) Why wavelets are excellent for impulse detection (8 minutes)

### 5.1 What impulses look like to wavelets

An impulse:

* Is short
* Has sharp edges
* Matches wavelets well at small scales

Result:

* Strong wavelet coefficients localized in time
* Much clearer than FFT peaks

### 5.2 Common impulse-detection scenarios

* Bearing faults (repeated impacts)
* Switch-mode power supply noise
* Mechanical cracks
* Biomedical spikes (QRS complexes)
* Network intrusion bursts

### 5.3 Practical detection idea (no math)

1. Compute wavelet transform
2. Look at **small-scale coefficients**
3. Threshold or track peaks
4. Map back to time

This is often far more reliable than FFT-based methods.

---

### Stop & Try #2 (5 minutes)

Ask learners:

> Why is an impulse “hard” for FFT but “easy” for wavelets?

Expected reasoning:

* FFT spreads impulse energy everywhere
* Wavelets are localized in time

That’s the core insight.

---

## 6) A minimal wavelet demo (Python) (8 minutes)

This is classroom-friendly and practical.

### 6.1 Continuous Wavelet Transform (visualization)

```python
import numpy as np
import pywt
import matplotlib.pyplot as plt

def wavelet_scalogram(x, fs, wavelet="morl"):
    scales = np.arange(1, 128)
    coeffs, freqs = pywt.cwt(x, scales, wavelet, sampling_period=1/fs)
    return coeffs, freqs
```

Visualization:

```python
plt.imshow(np.abs(coeffs), extent=[0, len(x)/fs, freqs[-1], freqs[0]],
           aspect="auto", cmap="viridis")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.title("Wavelet Scalogram")
plt.colorbar(label="Magnitude")
plt.show()
```

**Teaching narration:**

* Similar to a spectrogram
* High frequencies automatically use short windows
* Low frequencies automatically use long windows

---

### 6.2 Discrete Wavelet Transform (multiresolution)

```python
def dwt_decompose(x, wavelet="db4", level=4):
    coeffs = pywt.wavedec(x, wavelet, level=level)
    return coeffs
```

* `coeffs[0]` → slow trend
* `coeffs[1:]` → details at decreasing scales

---

## 7) Choosing a wavelet (keep it simple) (6 minutes)

This scares beginners — it shouldn’t.

### 7.1 Common beginner-friendly choices

* **Morlet** (CWT): great for visualization
* **Daubechies (db4, db6)**: common for impulses
* **Symlets**: good symmetry, stable
* **Haar**: simplest, very sharp edges

### 7.2 Practical rule of thumb

* Visualization → **Morlet**
* Impulse detection → **db4** or **sym**
* Teaching basics → **Haar**

**Teaching line:**

> “Choosing a wavelet is like choosing a camera lens — start with a standard one.”

---

## 8) Wavelets vs STFT vs PSD (big picture) (5 minutes)

| Tool     | Best for                                  |
| -------- | ----------------------------------------- |
| FFT      | Stationary frequency content              |
| PSD      | Average power distribution                |
| STFT     | Time-varying frequencies                  |
| Wavelets | Transients, impulses, multiscale behavior |

**Key insight:**
Wavelets don’t replace STFT — they complement it.

---

## 9) Common mistakes & diagnostics (7 minutes)

### Mistake 1: Expecting a single “correct” wavelet

There isn’t one.

**Fix:** start simple, compare results.

### Mistake 2: Over-interpreting coefficients

Large coefficients ≠ fault automatically.

**Fix:** compare with baseline signals.

### Mistake 3: Too many levels

Noise dominates at very fine scales.

**Fix:** focus on scales matching expected event duration.

### Mistake 4: Ignoring signal preprocessing

DC offset and trends can dominate.

**Fix:** detrend or high-pass if needed.

### Mistake 5: Using wavelets when FFT would suffice

Unnecessary complexity.

**Fix:** ask first: *Is the signal non-stationary or impulsive?*

---

## 10) Application mini-modules (pick 2–3) (8–10 minutes)

### Module A — Bearing fault detection

* Wavelets isolate repetitive impacts
* Track coefficient energy over time
* Detect early-stage faults

### Module B — Biomedical spike detection

* QRS complexes in ECG
* Neural spikes
* Wavelets preserve timing and shape

### Module C — Structural health monitoring

* Crack events
* Acoustic emission bursts
* Wavelets outperform FFT for onset detection

### Module D — Power electronics

* Switching transients
* EMI bursts
* Time-localized frequency content

---

## 11) Practical cheat sheet (4 minutes)

### When to use wavelets

* Impulses
* Transients
* Signals with multiple time scales
* Fault/event detection

### Safe defaults

* CWT + Morlet for visualization
* DWT + db4 for detection
* Focus on small scales for impulses

### Design mindset

* Think in **time scales**, not frequencies
* Match wavelet scale to expected event duration

---

## 12) Wrap-up: what learners should remember (2 minutes)

1. Wavelets adapt time resolution to frequency.
2. Multiresolution analysis separates slow trends and fast details.
3. Wavelets excel at impulses and transients.
4. CWT = visualization; DWT = features.
5. Use wavelets when FFT/STFT struggle with sharp events.

---

# Final check (as you requested)

**Do you think a reader with no strong mathematical background can understand this wavelet framework as written?**

If any part feels abstract (especially “scales” or “multiresolution”), tell me which section and I’ll rewrite it using an even stronger everyday analogy (zoom lens, audio equalizer bands, or geological layers).
