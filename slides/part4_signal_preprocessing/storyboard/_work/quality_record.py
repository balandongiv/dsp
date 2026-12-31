"""One damaged motor record, repaired topic by topic (simulation for the four quality-after slides)."""
import numpy as np
from slider_values import motor

A = np.asarray(motor, float); n = A.size; t = np.arange(n) * 2.0      # ms, reference
drift = 0.5 + 0.5 * t / t[-1]                                          # sensor error, m/s2
raw = A + drift
SPIKE, GAP = 62, [30, 31]
raw[SPIKE] += 3.0
raw[GAP] = np.nan

def panel(name, x):
    e = x - A; ok = ~np.isnan(x)
    print(f"{name:10} empty {int((~ok).sum())}  largest |error| {np.nanmax(abs(e)):.3f} at {t[np.nanargmax(abs(e))]:.0f} ms  mean error {np.nanmean(e):+.3f}  range {np.nanmin(x):.2f}..{np.nanmax(x):.2f}")

def hampel(x, half=4, k=3):
    out = []
    for i in range(half, n - half):
        w = x[i-half:i+half+1]; w = w[~np.isnan(w)]
        m = np.median(w); lim = k * 1.4826 * np.median(abs(w - m))
        if not np.isnan(x[i]) and abs(x[i] - m) > lim: out.append((i, round(float(x[i]), 3), round(float(m), 3), round(float(lim), 3)))
    return out

if __name__ == "__main__":
    print("A first cycle", np.round(A[:21], 3)); print("raw at spike", raw[SPIKE], "true", A[SPIKE], "hampel", hampel(raw))
    panel("raw", raw)
    x = raw.copy(); x[SPIKE] = np.nan; panel("outliers", x)
    ok = ~np.isnan(x); y = x.copy(); y[~ok] = np.interp(t[~ok], t[ok], x[ok]); panel("gaps", y)
    print("fills", {int(t[i]): (round(y[i], 3), round(A[i] + drift[i], 3)) for i in GAP + [SPIKE]})
    z = y - drift; panel("baseline", z)
    g = A / 9.80665; print("second sensor in g: peak", np.nanmax(g), "peak m/s2", A.max(), "at", t[A.argmax()])
    print("largest in g after repair", np.nanmax(z / 9.80665))
