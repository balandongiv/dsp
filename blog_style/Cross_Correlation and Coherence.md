# Cross-Correlation & Coherence

**Multichannel analysis and coupling between sensors — application-first, blog-style, ~40 minutes**

> **Audience**: readers who already analyze single signals (FFT/PSD/STFT) and now face **multiple sensors** and ask: *“Are these signals related?”*
> **Promise**: no derivations. We focus on **what cross-correlation and coherence mean**, **when to use each**, and **how to interpret results in real systems**.

---

## 0) How to read this lecture (2 minutes)

Read it like a blog. Pause at **Stop & Try** sections to turn it into a ~40-minute class.

**Math-background check:**
If a reader is okay with:

* “Two sensors may influence each other”
* “Similarity can depend on time delay”
* “Coupling can depend on frequency”

…then they can understand correlation and coherence.

---

## 1) Why single-signal analysis is not enough (4 minutes)

FFT, PSD, STFT, and wavelets answer:

* *What is happening inside one signal?*

But real systems often have **multiple sensors**:

* Microphone array
* Multiple accelerometers on a machine
* Input vs output of a system
* EEG electrodes
* Upstream vs downstream measurements

The questions change:

* Are two signals **related at all**?
* Is one **delayed** relative to the other?
* Are they **coupled at specific frequencies**?
* Is the relationship **stable or random**?

That’s where **cross-correlation** and **coherence** come in.

---

## 2) Cross-correlation: similarity vs time delay (8 minutes)

### 2.1 Intuitive meaning

Cross-correlation answers:

> “If I slide one signal past another, how similar do they look at each shift?”

Instead of comparing signals **at the same time**, we:

* Shift one signal forward/backward
* Measure similarity at each shift (lag)

The result:

* A curve of similarity vs time lag

### 2.2 What the peak tells you

* **Lag of peak** → time delay between signals
* **Height of peak** → strength of similarity

Example interpretations:

* Peak at +10 ms → sensor B reacts 10 ms after sensor A
* Peak near zero → signals move together
* No clear peak → little direct relationship

![Image](https://www.researchgate.net/publication/51035763/figure/fig1/AS%3A305976788963331%401449961959170/Example-of-time-lag-estimation-using-cross-correlation-coefficient.png)

![Image](https://www.researchgate.net/publication/241831429/figure/fig3/AS%3A298565227302915%401448194905880/Example-of-the-use-of-a-cross-correlation-based-method-to-calculate-the-lag-between-two.png)

![Image](https://www.researchgate.net/publication/281288869/figure/fig3/AS%3A614118826446863%401523428746262/Original-signals-and-cross-correlation-functions-of-the-proof-of-principle-study-A-E.png)

### 2.3 Where cross-correlation shines

* Time delay estimation
* Event alignment
* Echo detection
* Source localization (with multiple sensors)
* Trigger propagation analysis

### 2.4 Where it struggles

* Strong noise can hide correlation
* Frequency-dependent relationships get mixed together
* Nonstationary coupling can smear results

**Key insight:**
Cross-correlation lives entirely in the **time domain**.

---

### Stop & Try #1 (5 minutes)

Ask learners:

> Two accelerometers are mounted along a beam.
> A vibration travels down the beam.
> What would you expect the cross-correlation to show?

Expected reasoning:

* A clear peak
* Peak lag equals wave travel time between sensors

If they answer that, they understand correlation.

---

## 3) Practical cross-correlation workflow (6 minutes)

### Step A — Preprocess signals

* Remove mean (DC offset)
* Optionally band-limit (to focus on relevant dynamics)

### Step B — Compute cross-correlation

* Normalize if you want values between −1 and 1
* Focus on a reasonable lag range

### Step C — Interpret carefully

* Peak ≠ causality (just timing similarity)
* Multiple peaks → periodic structure
* Broad peak → uncertain delay

### Minimal Python demo

```python
import numpy as np
from scipy import signal

def cross_correlation(x, y, fs):
    x = x - np.mean(x)
    y = y - np.mean(y)

    corr = signal.correlate(y, x, mode="full")
    lags = signal.correlation_lags(len(y), len(x), mode="full")
    lags_time = lags / fs

    corr = corr / np.max(np.abs(corr))  # normalize
    return lags_time, corr
```

**Teaching narration:**

* We slide one signal past the other
* Lag tells us delay
* Normalization helps comparison

---

## 4) Why cross-correlation is not the whole story (4 minutes)

Imagine:

* Two sensors share a **common vibration frequency**
* But one also has extra unrelated noise

Cross-correlation might:

* Show weak similarity overall
* Miss strong coupling at a specific frequency

So we ask a deeper question:

> “At which frequencies are these signals actually connected?”

That’s where **coherence** comes in.

---

## 5) Coherence: frequency-dependent coupling (8 minutes)

### 5.1 Intuitive meaning

Coherence answers:

> “At this frequency, how consistently are these two signals related?”

Instead of time shifts, coherence works in the **frequency domain**.

It tells you:

* Whether energy at a given frequency in signal A
* Predicts energy at the same frequency in signal B

### 5.2 What coherence values mean

Coherence ranges from **0 to 1**:

* **0** → no consistent relationship
* **1** → perfectly coupled at that frequency

Think of it as:

> “Correlation, but per frequency.”

### 5.3 Why averaging matters

Coherence is usually computed using **Welch-style averaging**:

* Split signals into segments
* Compute cross-spectra
* Average to reduce randomness

This makes coherence:

* Much more stable than single FFT comparisons
* Reliable for diagnostics

---

![Image](https://www.researchgate.net/publication/259922588/figure/fig4/AS%3A642465862275074%401530187206303/The-coherence-function-H-vP-frequency-domain-a-and-the-maximum-M-vP-time-domain-b.png)

![Image](https://www.researchgate.net/publication/8052022/figure/fig5/AS%3A267646239244362%401440823244569/Example-of-a-magnitude-squared-coherence-plot-Magnitude-coherence-between-two-motor-unit.png)

![Image](https://www.mdpi.com/jsan/jsan-14-00045/article_deploy/html/images/jsan-14-00045-g006.png)

---

### Stop & Try #2 (5 minutes)

Ask learners:

> Two sensors show high coherence at 30 Hz but low coherence elsewhere.
> What does that tell you?

Expected reasoning:

* They are strongly coupled at 30 Hz
* That frequency likely corresponds to a shared physical mechanism

That’s the key interpretation skill.

---

## 6) Practical coherence workflow (7 minutes)

### Step A — Decide what “coupling” means

Examples:

* Mechanical transmission
* Electrical interference
* Control loop interaction
* Physiological synchronization

### Step B — Compute coherence

Use standard library functions — don’t roll your own.

### Minimal Python demo

```python
from scipy import signal

def compute_coherence(x, y, fs, nperseg=1024):
    freqs, coh = signal.coherence(
        x, y,
        fs=fs,
        window="hann",
        nperseg=nperseg
    )
    return freqs, coh
```

**Teaching narration:**

* Same segmenting idea as Welch PSD
* Output: coherence vs frequency
* Values near 1 indicate strong coupling

### Step C — Interpret with context

* High coherence ≠ causality
* Low coherence may mean:

    * noise dominance
    * nonlinear coupling
    * time-varying relationship

---

## 7) Cross-correlation vs coherence (big picture) (5 minutes)

| Tool              | Best answers                                |
| ----------------- | ------------------------------------------- |
| Cross-correlation | “Is there a time delay between signals?”    |
| Coherence         | “At which frequencies are signals coupled?” |

**Key insight:**
They are **complementary**, not competitors.

Often you:

1. Use coherence to find *where* coupling exists
2. Use cross-correlation to find *when* signals align

---

## 8) Common mistakes & diagnostics (7 minutes)

### Mistake 1: Assuming correlation implies causation

It doesn’t.

**Fix:** combine with physical reasoning.

### Mistake 2: Ignoring preprocessing

DC offsets and trends distort results.

**Fix:** detrend, band-limit when appropriate.

### Mistake 3: Using coherence on nonstationary signals blindly

Averaging can hide transient coupling.

**Fix:** analyze segments or combine with STFT/wavelets.

### Mistake 4: Over-interpreting small coherence bumps

Noise can create spurious structure.

**Fix:** compare against baseline or confidence thresholds.

### Mistake 5: Expecting perfect coherence in real systems

Real sensors are noisy and imperfect.

**Fix:** look for *consistent patterns*, not perfection.

---

## 9) Application mini-modules (pick 2–3) (8–10 minutes)

### Module A — Structural vibration analysis

* Coherence between accelerometers reveals load paths
* Cross-correlation estimates wave travel time

### Module B — Control systems

* Input–output coherence identifies effective bandwidth
* Low coherence → unmodeled dynamics or noise

### Module C — EEG / biomedical signals

* Coherence measures functional connectivity
* Cross-correlation finds lead–lag relationships

### Module D — EMI and interference detection

* High coherence at 50/60 Hz → shared power-line coupling

---

## 10) Practical cheat sheet (4 minutes)

### Use cross-correlation when:

* Timing and delay matter
* You expect propagation or echoes
* Events are clear in time

### Use coherence when:

* Frequency-specific coupling matters
* Noise is significant
* You want stable, averaged metrics

### Safe defaults

* Detrend signals
* Use Welch-style parameters
* Interpret results with physics in mind

---

## 11) Wrap-up: what learners should remember (2 minutes)

1. Cross-correlation finds **time delays and similarity**.
2. Coherence finds **frequency-dependent coupling**.
3. Correlation is time-domain; coherence is frequency-domain.
4. High values ≠ causation — context matters.
5. Together, they unlock multichannel insight.

---

# Final check (as you requested)

**Do you think a reader with no strong mathematical background can understand this cross-correlation & coherence framework as written?**

If any section feels abstract (especially “frequency-dependent coupling” or “averaging”), tell me which one and I’ll rewrite it using a stronger everyday analogy (echoes, gears, conversations, or crowds moving together).
