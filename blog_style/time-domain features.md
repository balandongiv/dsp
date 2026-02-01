# Statistical Features from the Time Domain

**RMS, kurtosis, skewness, crest factor — application-first, blog-style, ~40 minutes**

> **Audience**: readers who want *useful numbers* from raw signals without heavy math.
> **Promise**: no derivations. We focus on **what each feature tells you**, **when it’s reliable**, and **how to use it for diagnostics, monitoring, and ML features**.

---

## 0) How to read this lecture (2 minutes)

Read straight through. Pause at **Stop & Try** sections to turn this into a ~40-minute class.

**Math-background check:**
If a reader is okay with:

* “Average size,” “spikiness,” and “asymmetry”
* “Features summarize behavior”
* “Noise and outliers matter”

…then they can use time-domain statistics confidently.

---

## 1) Why time-domain features still matter (4 minutes)

Before FFTs, PSDs, and wavelets—there’s the **time domain**.
And it’s not “primitive”; it’s **powerful**.

Why engineers still rely on time-domain statistics:

* Fast to compute (great for embedded systems)
* Intuitive to interpret
* Robust for trend tracking
* Excellent as **features** for ML / condition monitoring

Common uses:

* Vibration health indicators
* Audio loudness and distortion
* Power and energy estimation
* Fault detection (spikes, impacts)
* First-pass screening before spectral analysis

**Key idea:**

> Time-domain features tell you *how the signal behaves*, not *where the frequencies are*.

---

## 2) The four features we’ll focus on (overview) (3 minutes)

We’ll cover four widely used features:

| Feature      | What it answers                     |
| ------------ | ----------------------------------- |
| RMS          | “How strong is the signal overall?” |
| Skewness     | “Is it biased to one side?”         |
| Kurtosis     | “Is it spiky or impulsive?”         |
| Crest factor | “How extreme are the peaks?”        |

These show up constantly in:

* vibration standards
* rotating machinery diagnostics
* audio engineering
* signal-based ML pipelines

![Image](https://www.researchgate.net/publication/277722939/figure/fig3/AS%3A322164084494340%401453821311673/Time-domain-and-frequency-domain-waveforms-of-the-input-and-output-signals-of-the.png)

![Image](https://www.investopedia.com/thmb/wpjQdp5c2e3qcKoRXJ2VGJQVhzw%3D/1500x0/filters%3Ano_upscale%28%29%3Amax_bytes%28150000%29%3Astrip_icc%28%29/UsingCommonStockProbabilityDistributionMethods7_2-bf0c0523b21a4c1fa3a7d09e8869e9bb.png)

![Image](https://www.researchgate.net/publication/271652665/figure/fig1/AS%3A295020184784914%401447349701671/Waveform-a-time-varying-signal-of-kurtosis-b-which-shows-that-the-kurtosis-value.png)

![Image](https://www.researchgate.net/publication/320875321/figure/fig1/AS%3A1086520807165974%401636058155132/The-signal-and-its-spectrum-a-is-the-signal-c-is-the-impulsive-signal-and-e-is_Q320.jpg)

---

## 3) RMS — signal strength you can trust (6 minutes)

### 3.1 Intuition (no math)

**RMS (Root Mean Square)** answers:

> “If this signal were delivering energy, how strong would it be on average?”

Think of RMS as:

* The “effective level” of the signal
* A better version of “average magnitude”

Why not just average?

* Signals oscillate around zero
* RMS accounts for both positive and negative swings

### 3.2 When RMS is useful

* Loudness / vibration severity
* Energy or power-related metrics
* Trend monitoring over time

Examples:

* Increasing RMS in vibration → wear or imbalance
* RMS of noise band → sensor degradation
* RMS of audio → perceived loudness proxy

### 3.3 Failure modes

* RMS hides **rare spikes**
* Two very different signals can have the same RMS

**Rule:**
RMS is great for *overall level*, not for *impulses*.

---

### Stop & Try #1 (3 minutes)

Two signals:

* A smooth sine wave
* A mostly quiet signal with occasional large spikes

Which might have similar RMS?
(Answer: both can — RMS alone can be misleading.)

---

## 4) Skewness — which way does the signal lean? (6 minutes)

### 4.1 Intuition

**Skewness** answers:

> “Is the signal distribution symmetric, or does it lean positive or negative?”

* **Zero skewness** → symmetric around the mean
* **Positive skewness** → more/larger positive excursions
* **Negative skewness** → more/larger negative excursions

This is easiest to see in a **histogram**.

### 4.2 When skewness matters

* Sensor bias or saturation
* Asymmetric impacts
* Faults that produce one-sided events
* Biomedical signals with polarity effects

Examples:

* Impacts only in compression → positive skew
* Clipped negative swings → negative skew
* DC offset drift → skew changes over time

### 4.3 Practical caution

* Skewness is sensitive to outliers
* Needs enough data to be meaningful

**Rule:**
Use skewness to detect *directional asymmetry*, not general noise.

---

### Stop & Try #2 (3 minutes)

If a vibration signal shows strong positive skewness, what might that suggest physically?
(Answer: one-sided impacts, mounting issues, or sensor bias.)

---

## 5) Kurtosis — the impulse detector (very important) (8 minutes)

### 5.1 Intuition

**Kurtosis** answers:

> “How spiky is this signal compared to a smooth reference?”

* Low kurtosis → smooth, noise-like
* High kurtosis → sharp, impulsive events

This is why kurtosis is famous in:

* bearing fault detection
* impact monitoring
* transient detection

### 5.2 Why kurtosis is powerful

Impulses:

* Are rare
* Have large amplitude
* Don’t change RMS much

Kurtosis:

* Barely notices smooth oscillations
* Reacts strongly to spikes

**Teaching line:**

> “RMS measures *how much*. Kurtosis measures *how sudden*.”

### 5.3 Practical interpretation

* Rising kurtosis with stable RMS → early fault stage
* Very high kurtosis → impacts, looseness, cracks
* Kurtosis near baseline → mostly Gaussian-like noise

### 5.4 Failure modes

* Extremely sensitive to outliers
* Can be fooled by electrical glitches
* Needs consistent preprocessing

**Rule:**
Always interpret kurtosis **with RMS** and domain knowledge.

---

### Stop & Try #3 (4 minutes)

Why is kurtosis often better than RMS for early bearing fault detection?
(Answer: early faults create rare impulses, not large average energy.)

---

## 6) Crest factor — peaks vs average (6 minutes)

### 6.1 Intuition

**Crest factor** answers:

> “How extreme are the peaks compared to the average level?”

It compares:

* Maximum absolute value
* To RMS level

High crest factor means:

* Occasional very large peaks
* Otherwise relatively low average energy

### 6.2 When crest factor is useful

* Impact detection
* Signal clipping detection
* Shock and transient monitoring
* Audio distortion checks

Examples:

* Healthy rotating machine → moderate crest factor
* Damaged bearing → rising crest factor
* Clipped audio → artificially reduced crest factor

### 6.3 Failure modes

* Very sensitive to a single bad sample
* Saturation can *lower* crest factor misleadingly

**Rule:**
Crest factor is a **peak detector**, not a stability metric.

---

## 7) Putting the features together (this is key) (7 minutes)

Individually, features can mislead.
Together, they tell a story.

### 7.1 Common diagnostic patterns

| RMS | Kurtosis | Crest factor | Likely interpretation    |
| --- | -------- | ------------ | ------------------------ |
| ↑   | ~        | ~            | General energy increase  |
| ~   | ↑        | ↑            | Impulsive fault emerging |
| ↑   | ↑        | ↑            | Severe impacts           |
| ~   | ~        | ↑            | Rare spikes              |
| ↑   | ~        | ↓            | Saturation or clipping   |

(↑ increasing, ~ stable)

### 7.2 Feature vectors for ML

Time-domain statistics are often used as:

* Inputs to classifiers
* Health indicators
* Trend features

They’re popular because:

* Fast
* Interpretable
* Low data requirements

---

## 8) Minimal Python feature extraction (practical) (6 minutes)

```python
import numpy as np
from scipy import stats

def time_domain_features(x):
    x = np.asarray(x)
    x = x - np.mean(x)

    rms = np.sqrt(np.mean(x**2))
    skewness = stats.skew(x)
    kurt = stats.kurtosis(x, fisher=False)  # "standard" kurtosis
    crest = np.max(np.abs(x)) / rms if rms > 0 else 0

    return {
        "RMS": rms,
        "Skewness": skewness,
        "Kurtosis": kurt,
        "CrestFactor": crest
    }
```

**Teaching narration:**

* Remove DC first
* Compute features on consistent windows
* Track trends over time, not just single values

---

## 9) Common mistakes & diagnostics (7 minutes)

### Mistake 1: Computing features on inconsistent window lengths

Results won’t be comparable.

**Fix:** keep window length fixed.

### Mistake 2: Ignoring preprocessing

DC offsets and trends distort statistics.

**Fix:** detrend, mean-remove.

### Mistake 3: Over-trusting a single feature

One number rarely tells the whole story.

**Fix:** use feature combinations.

### Mistake 4: Blindly thresholding kurtosis or crest factor

Noise spikes can fool you.

**Fix:** confirm with raw waveform or other features.

### Mistake 5: Forgetting sensor limits

Clipping distorts all statistics.

**Fix:** check saturation before analysis.

---

## 10) Application mini-modules (pick 2–3) (8–10 minutes)

### Module A — Rotating machinery

* RMS → severity
* Kurtosis → early faults
* Crest factor → impacts

### Module B — Audio quality monitoring

* RMS → loudness
* Crest factor → headroom / distortion
* Skewness → asymmetry or DC bias

### Module C — Biomedical signals

* RMS → signal strength
* Skewness → polarity changes
* Kurtosis → spike detection

### Module D — Embedded anomaly detection

* Time-domain features as low-power health indicators

---

## 11) Practical cheat sheet (4 minutes)

### Use RMS when:

* You care about energy or level

### Use kurtosis when:

* You care about impulses or faults

### Use skewness when:

* Directional asymmetry matters

### Use crest factor when:

* Peaks and shocks matter

**Golden rule:**

> Never interpret these features without looking at the waveform at least once.

---

## 12) Wrap-up: what learners should remember (2 minutes)

1. Time-domain features are fast and interpretable.
2. RMS measures strength, not impulsiveness.
3. Kurtosis and crest factor reveal spikes and impacts.
4. Skewness shows asymmetry and bias.
5. Feature combinations tell the real story.

---

# Final check (as requested)

**Do you think a reader with no strong mathematical background can understand these time-domain features as written?**

If any feature (especially kurtosis or crest factor) still feels abstract, tell me which one and I’ll rewrite it using an even more concrete physical analogy (hammer hits, ocean waves, or audio pops).
