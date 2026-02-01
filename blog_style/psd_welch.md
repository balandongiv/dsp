# Power Spectral Density (PSD) & Welch’s Method

**Variance vs resolution, bandpower — application-first, blog-style, ~40 minutes**

> **Audience**: readers who can read FFT plots but don’t want probability theory or derivations.
> **Promise**: no math proofs. We focus on **what PSD means**, **why raw FFTs are noisy**, **how Welch’s method fixes that**, and **how to compute and interpret bandpower in real systems**.

---

## 0) How to read this lecture (2 minutes)

Read straight through. Pause at the **Stop & Try** sections to turn it into a ~40-minute class.

**Math-background check:**
If a reader is okay with:

* “Energy spread over frequencies”
* “Averaging reduces randomness”
* “Tradeoff between detail and stability”

…then they can understand PSD and Welch.

---

## 1) Why FFT magnitude is often *not enough* (4 minutes)

You already know how to compute an FFT and plot magnitude vs frequency.

But in real data, FFT plots often look:

* **Jagged**
* **Inconsistent** from one time segment to another
* Hard to compare quantitatively

That’s because:

* Real signals are noisy
* Finite data lengths create randomness in spectral estimates
* A single FFT is a **high-variance estimate**

**Key motivation for PSD:**

> We want a spectrum that tells us **how power is distributed across frequencies**, not just “what peaks appear in one snapshot.”

PSD gives you:

* A **statistical view** of frequency content
* Something you can **average, compare, and integrate**

---

## 2) What PSD really means (without probability theory) (6 minutes)

### 2.1 Intuitive definition

Think of PSD as answering:

> “If I look at this signal for a long time, how much power lives near each frequency?”

Instead of asking:

* “What frequencies appear *right now*?” (FFT)

PSD asks:

* “On average, where does the signal spend its energy?”

### 2.2 Units matter (but don’t panic)

PSD is typically expressed as:

* **power per Hz**

Meaning:

* Taller PSD → more energy around that frequency
* Wider frequency band → more total power if you integrate

**Key idea:**
PSD lets you meaningfully compare:

* different recordings
* different segment lengths
* different noise conditions

### 2.3 FFT vs PSD (plain language)

| FFT magnitude                     | PSD                     |
| --------------------------------- | ----------------------- |
| Snapshot                          | Statistical estimate    |
| High variance                     | Reduced variance        |
| Depends strongly on window length | Normalized per Hz       |
| Hard to compare across runs       | Designed for comparison |

**Math-background check:**
Did “power per Hz” feel intuitive? If yes, we’re good.

---

## 3) Why single-segment PSD estimates are noisy (variance problem) (6 minutes)

Imagine this experiment:

* You take 1 second of noisy sensor data
* Compute FFT → square magnitude → call it “PSD”

Repeat with a *different* 1-second chunk:

* The PSD wiggles differently
* Peaks move slightly
* Noise floor jumps

Nothing physical changed — only the randomness of noise did.

This is the **variance problem**:

* Short data records → high variance spectral estimates
* Longer records → lower variance, but worse time localization

So we face a classic tradeoff:

> **Variance vs resolution**

* Long segment → good frequency resolution, poor averaging
* Short segment → poor resolution, high variance
* We want the **best of both**

---

## 4) Welch’s Method: the practical solution (10 minutes)

Welch’s method is the industry-standard fix.

### 4.1 The idea (no equations)

Instead of:

* one long FFT
* or one short FFT

Welch says:

1. Split data into **overlapping segments**
2. Window each segment
3. Compute PSD for each segment
4. **Average** them

Averaging reduces randomness.

### 4.2 Why overlap?

Overlapping:

* Reuses data efficiently
* Improves variance reduction
* Keeps resolution reasonable

Typical overlap:

* **50%** (very common)
* Sometimes 75% for smoother estimates

### 4.3 What Welch actually improves

Welch’s method:

* **Reduces variance** (smoother PSD)
* Keeps frequency resolution tied to segment length
* Produces PSDs that are **repeatable and comparable**

**Teaching line:**

> “Welch trades a bit of frequency sharpness for a lot of statistical stability.”

---

### Stop & Try #1 (5 minutes)

Ask learners:

* Would you rather see a spectrum that is:

    * jagged but sharp?
    * smooth but slightly blurred?

In diagnostics, monitoring, and science, the answer is almost always:

> “Smooth and trustworthy.”

---

## 5) Variance vs resolution: the design knobs (8 minutes)

These are the parameters learners actually tune.

### 5.1 Segment length

* Longer segments:

    * Better frequency resolution
    * Fewer segments → less averaging
* Shorter segments:

    * Worse resolution
    * More segments → more averaging

**Rule of thumb:**
Pick the shortest segment that still resolves the frequencies you care about.

### 5.2 Window choice

Most Welch implementations default to:

* **Hann window**

Why?

* Good leakage control
* Plays well with overlap
* Safe default

(Yes, window choice affects PSD scaling — libraries handle this for you.)

### 5.3 Overlap percentage

* 0% overlap → simple averaging
* 50% overlap → standard choice
* More overlap → smoother PSD, more computation

### 5.4 Number of averages = variance reduction

More segments averaged → lower variance.

**Key mental model:**

* PSD smoothness ≈ “how many chunks contributed”

---

## 6) A minimal Welch PSD code demo (Python) (8 minutes)

This is classroom-friendly and practical.

```python
import numpy as np
from scipy import signal

def welch_psd(x, fs, nperseg=1024, noverlap=512):
    """
    Compute PSD using Welch's method.
    Returns frequencies (Hz) and PSD (power/Hz).
    """
    freqs, psd = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density"
    )
    return freqs, psd
```

**Teaching narration (no math):**

* `nperseg` controls frequency resolution
* `noverlap` controls how much averaging we get
* `scaling="density"` gives PSD (power per Hz)

**Key reassurance:**
You do *not* need to manually normalize FFTs — the function does it correctly.

---

## 7) Bandpower: turning PSD into numbers you can act on (8 minutes)

PSD plots are great — but often you want **one number**.

That’s where **bandpower** comes in.

### 7.1 What bandpower means

Bandpower =

> “Total power contained within a frequency band”

You get it by:

* Integrating PSD over a frequency range

No derivation needed — just:

* area under the PSD curve between two frequencies

### 7.2 Why bandpower is powerful

Bandpower lets you:

* Track trends over time
* Set thresholds
* Compare conditions

Common examples:

* EEG: delta, theta, alpha, beta band power
* Vibration: power around fault frequencies
* Audio: low-band vs high-band energy
* Noise analysis: in-band vs out-of-band power

### 7.3 Practical bandpower code

```python
def bandpower(freqs, psd, f_low, f_high):
    """
    Compute bandpower by integrating PSD over [f_low, f_high].
    """
    idx = np.logical_and(freqs >= f_low, freqs <= f_high)
    return np.trapz(psd[idx], freqs[idx])
```

**Teaching narration:**

* PSD is “power per Hz”
* Integrating over Hz gives total power
* That’s why units make sense

---

### Stop & Try #2 (5 minutes)

Give learners a PSD and ask:

* Which band would you integrate to:

    * detect hum?
    * detect vibration fault?
    * measure signal quality vs noise?

If they can answer without equations, they understand bandpower.

---

## 8) Common mistakes & diagnostics (7 minutes)

### Mistake 1: Using raw FFT magnitude as “power”

FFT magnitude is not normalized per Hz.

**Fix:** use PSD (Welch).

### Mistake 2: Segment too short → misleading smoothness

If resolution is too low, peaks blur into bands.

**Fix:** increase `nperseg`.

### Mistake 3: Segment too long → noisy PSD

Not enough averaging.

**Fix:** reduce `nperseg` or increase overlap.

### Mistake 4: Forgetting window effects

Window choice affects leakage and variance.

**Fix:** stick with Hann unless you know why not.

### Mistake 5: Comparing PSDs with different settings

Different segment lengths → different resolution.

**Fix:** keep PSD parameters consistent when comparing runs.

### Mistake 6: Integrating bandpower outside Nyquist

Meaningless region.

**Fix:** always check frequency axis limits.

---

## 9) Application mini-modules (pick 2–3) (8–10 minutes)

### Module A — Sensor noise monitoring

Track bandpower above a cutoff to quantify noise growth over time.

**Example:**
High-frequency bandpower rising → bearing wear or loose mounting.

---

### Module B — Biomedical rhythms

Compute bandpower in physiological bands and track changes.

**Key idea:**
PSD smoothness matters more than sharp peaks here.

---

### Module C — Communication interference detection

Compare in-band vs out-of-band bandpower to detect interference or jamming.

---

### Module D — Control system diagnostics

Monitor low-frequency bandpower to detect drift or oscillations.

---

## 10) Practical cheat sheet (4 minutes)

### When to use Welch PSD

* Noisy signals
* Quantitative comparison
* Trend monitoring
* Bandpower metrics

### Typical starting values

* `nperseg`: 1024 or 2048
* overlap: 50%
* window: Hann

### Remember

* PSD = smoother, statistical view
* FFT = snapshot view
* Bandpower = actionable scalar metric

---

## 11) Wrap-up: what learners should remember (2 minutes)

1. FFT snapshots are noisy; PSD averages behavior.
2. Welch’s method reduces variance by averaging windowed segments.
3. Segment length controls **resolution**; averaging controls **variance**.
4. Bandpower turns PSD into meaningful numbers.
5. PSD + bandpower = standard tools in real systems.

---

# Final check (as you requested)

**Do you think a reader with no strong mathematical background can understand this PSD & Welch framework as written?**

If any part feels too abstract (e.g., “power per Hz,” “variance”), tell me which section and I’ll rewrite it using an even more concrete analogy (sound levels, terrain maps, or energy buckets).
