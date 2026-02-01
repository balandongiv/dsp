# Spectral Features from the Frequency Domain

**Bandpower, envelope analysis, demodulation — application-first, blog-style, ~40 minutes**

> **Audience**: readers who already understand FFT/PSD at a practical level and now want **numbers and features** they can track, threshold, or feed into diagnostics/ML.
> **Promise**: no derivations. We focus on **what each spectral feature means**, **why it’s useful**, and **how it connects to real physical mechanisms**.

---

## 0) How to read this lecture (2 minutes)

Read straight through. Pause at **Stop & Try** sections to turn it into a ~40-minute class.

**Math-background check:**
If a reader is okay with:

* “Energy lives in frequency bands”
* “Modulation = something riding on something else”
* “We extract features to summarize behavior”

…then they can use spectral features confidently.

---

## 1) Why frequency-domain *features* (not just plots) matter (4 minutes)

FFT and PSD plots are great for **inspection**, but engineers often need:

* A **single number** to trend over time
* A **small set of features** for alarms or ML
* Metrics that are **less sensitive to noise** than raw peaks

That’s where **spectral features** come in.

They let you answer questions like:

* “Is vibration energy increasing in the fault band?”
* “Is there modulation at a characteristic frequency?”
* “Is noise creeping into a protected band?”

**Key idea:**

> Spectral features turn frequency information into **actionable numbers**.

---

## 2) Big picture: three families of spectral features (3 minutes)

We’ll focus on three extremely common ones:

| Feature family        | What it captures                            |
| --------------------- | ------------------------------------------- |
| Bandpower             | *How much energy lives in a frequency band* |
| Envelope analysis     | *Hidden modulation / impacts*               |
| Demodulation features | *What is riding on a carrier*               |

![Image](https://raphaelvallat.com/images/tutorials/bandpower/psd_area.png)

![Image](https://www.researchgate.net/publication/337408461/figure/fig2/AS%3A827482135617539%401574298523767/a-Envelope-spectrum-and-b-frequency-spectrum-band-selection-for-the-IRF-bearing-at.jpg)

![Image](https://ecelabs.njit.edu/ece489v2/images/lab1/fig5.jpg)

![Image](https://www.researchgate.net/publication/272420755/figure/fig1/AS%3A670706274693123%401536920245228/Waveform-and-spectrum-of-signals-in-DSB-WC-method-a-message-signal-b-modulated.png)

---

## 3) Bandpower — the workhorse spectral feature (8 minutes)

### 3.1 Intuition (no math)

**Bandpower** answers:

> “How much total power is contained between two frequencies?”

You take a PSD and **add up** the energy over a band.

That’s it.

### 3.2 Why bandpower is so useful

Bandpower:

* Is robust to small frequency shifts
* Smooths out noisy spectra
* Produces a stable scalar value

This makes it ideal for:

* Trend monitoring
* Threshold alarms
* Feature vectors

### 3.3 Typical use cases

* Vibration:

    * Power near bearing fault frequencies
    * Energy in high-frequency noise bands
* Audio:

    * Low-band vs high-band energy
* Communications:

    * In-band vs out-of-band interference
* Biomedical:

    * EEG rhythm band power

### 3.4 Interpretation patterns

* Bandpower ↑ steadily → degradation or increased activity
* Bandpower spikes → transient events
* Relative bandpower (ratio) → condition changes

**Rule:**
Bandpower is usually more meaningful than “the tallest FFT peak.”

---

### Stop & Try #1 (4 minutes)

If a machine’s speed slowly drifts, would you trust:

* a single FFT peak, or
* bandpower around the expected frequency?

(Answer: bandpower — it’s more robust.)

---

## 4) Envelope analysis — finding hidden impacts (10 minutes)

This is one of the most important ideas in practical diagnostics.

### 4.1 The core problem

Some faults:

* Do **not** appear clearly as peaks in the raw spectrum
* Are **amplitude-modulated** by impacts or defects

Classic example:

* Bearing faults

The impacts:

* Excite high-frequency resonances
* Repeat at a lower characteristic rate

The fault information is **hidden inside** the signal.

### 4.2 Envelope analysis (plain language)

Envelope analysis:

1. Isolates a high-frequency band
2. Extracts the **amplitude envelope**
3. Computes the spectrum of that envelope

The result:

* Low-frequency fault signatures become visible

**Teaching line:**

> “We look at how the *loudness* of a fast vibration changes over time.”

### 4.3 Why this works physically

* Impacts excite structure resonances
* Resonances ring at high frequency
* The *ringing amplitude* is modulated by impact repetition

FFT alone sees:

* “lots of high-frequency energy”

Envelope spectrum sees:

* “clear peaks at fault repetition rates”

### 4.4 When envelope analysis shines

* Bearing and gearbox diagnostics
* Repetitive impacts
* Early-stage faults
* Signals where RMS barely changes

### 4.5 When it fails

* No impulsive excitation
* Wrong band selection
* Very low SNR

**Rule:**
Envelope analysis needs **good band selection** to work.

---

### Stop & Try #2 (5 minutes)

Why does envelope analysis often detect faults **earlier** than RMS or raw FFT?

Expected reasoning:

* Early faults create weak impacts
* RMS barely changes
* Envelope isolates modulation caused by those impacts

---

## 5) Demodulation — a general view of “signals riding on signals” (8 minutes)

Envelope analysis is actually a special case of **demodulation**.

### 5.1 What demodulation means (intuitively)

Demodulation answers:

> “What information is riding on a faster carrier?”

Examples:

* AM radio
* Vibration impacts modulating resonance
* Power electronics switching ripple modulated by load
* Biological rhythms modulating muscle activity

### 5.2 Common demodulation features

After demodulation, you often extract:

* Bandpower of the demodulated signal
* Peak frequencies in the demodulated spectrum
* Statistical features of the envelope

### 5.3 Practical demodulation pipeline

1. Band-pass around carrier
2. Extract envelope (or analytic signal)
3. FFT / PSD of envelope
4. Extract features (bandpower, peaks)

This turns:

* “messy broadband spectrum”
  into
* “clear low-frequency features”

---

## 6) Minimal Python examples (practical, not fancy) (8 minutes)

### 6.1 Bandpower from PSD

```python
import numpy as np

def bandpower(freqs, psd, f_low, f_high):
    idx = (freqs >= f_low) & (freqs <= f_high)
    return np.trapz(psd[idx], freqs[idx])
```

**Teaching narration:**

* PSD = power per Hz
* Integrating over Hz gives total power

---

### 6.2 Envelope extraction (conceptual)

```python
from scipy import signal
import numpy as np

def envelope_signal(x):
    analytic = signal.hilbert(x)
    envelope = np.abs(analytic)
    return envelope
```

Typical workflow:

* Band-pass `x`
* Compute envelope
* Compute PSD of envelope
* Extract bandpower or peaks

---

## 7) Putting spectral features together (this is key) (7 minutes)

Individually, features can mislead.
Together, they reveal structure.

### 7.1 Common diagnostic patterns

| Feature             | Observation | Likely meaning         |
| ------------------- | ----------- | ---------------------- |
| RMS                 | ~           | No major energy change |
| High-freq bandpower | ↑           | Resonance excitation   |
| Envelope bandpower  | ↑           | Impacts or modulation  |
| Envelope peaks      | Appear      | Fault repetition rate  |

### 7.2 Feature stacks for ML

A typical spectral feature vector might include:

* Multiple bandpowers
* Envelope bandpower
* Dominant demodulated frequency
* Ratios between bands

Why this works:

* Each feature captures a different physical aspect
* Combined, they’re robust and interpretable

---

## 8) Common mistakes & diagnostics (7 minutes)

### Mistake 1: Using raw FFT peaks as features

Too sensitive to noise and drift.

**Fix:** use bandpower.

### Mistake 2: Envelope without band selection

Envelope of broadband noise is meaningless.

**Fix:** band-pass first.

### Mistake 3: Demodulating the wrong carrier

Wrong resonance → no fault visibility.

**Fix:** inspect spectrum to find resonant bands.

### Mistake 4: Over-trusting envelope peaks

Electrical noise can modulate too.

**Fix:** cross-check with time waveform and RMS.

### Mistake 5: Comparing features across inconsistent settings

Different FFT/PSD parameters distort comparisons.

**Fix:** standardize parameters.

---

## 9) Application mini-modules (pick 2–3) (8–10 minutes)

### Module A — Bearing fault monitoring

* High-frequency bandpower → resonance energy
* Envelope spectrum → fault frequencies
* Trend envelope bandpower for early detection

### Module B — Audio distortion analysis

* Bandpower in harmonics
* Envelope fluctuations → pumping artifacts

### Module C — Power electronics & EMI

* Carrier demodulation reveals switching patterns
* Envelope bandpower tracks load variation

### Module D — Biomedical signals

* EMG envelope power
* Tremor modulation frequencies

---

## 10) Practical cheat sheet (4 minutes)

### Use bandpower when:

* You want robust, trendable metrics
* Frequencies drift slightly
* Noise is present

### Use envelope analysis when:

* Faults create impacts
* Information is hidden in modulation

### Use demodulation when:

* You suspect “signal riding on signal”
* Direct FFT looks messy or uninformative

**Golden rule:**

> Always connect spectral features to a **physical mechanism**.

---

## 11) Wrap-up: what learners should remember (2 minutes)

1. Spectral features turn FFT/PSD into usable numbers.
2. Bandpower is the most robust frequency-domain feature.
3. Envelope analysis reveals hidden impulsive behavior.
4. Demodulation generalizes envelope analysis.
5. Features must be interpreted with physics, not in isolation.

---

# Final check (as requested)

**Do you think a reader with no strong mathematical background can understand these spectral features as written?**

If any part (especially envelope analysis or demodulation) still feels abstract, tell me which one and I’ll rewrite it using an even more concrete analogy (radio tuning, shaking a bell, or waves riding on waves).
