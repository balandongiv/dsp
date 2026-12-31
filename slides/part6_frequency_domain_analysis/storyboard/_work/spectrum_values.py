"""Checked numbers for the Part 6 storyboard. All signals are simulated. Amplitude = 2|X|/sum(window), 0 Hz and Nyquist without the 2."""
import numpy as np

def tone(f, a, fs, T, phase=0.0):
    t = np.arange(round(fs * T)) / fs
    return a * np.cos(2 * np.pi * f * t + phase)

def amp(x, fs, w=None, nfft=None):
    w = np.ones(len(x)) if w is None else w
    X = np.fft.rfft(x * w, nfft)
    a = np.abs(X) / w.sum(); a[1:] *= 2
    if (nfft or len(x)) % 2 == 0: a[-1] /= 2
    return np.fft.rfftfreq(nfft or len(x), 1 / fs), a

def periodic(kind, N):
    c = np.cos(2 * np.pi * np.arange(N) / N)
    return {"rect": np.ones(N), "hann": .5 - .5 * c, "hamming": .54 - .46 * c}[kind]
KINDS = ("rect", "hann", "hamming")
def show(f, a, lo, hi): return " ".join(f"{x:g}:{y:.3f}" for x, y in zip(f, a) if lo <= x <= hi)

print("A two tones, 3 Hz a2 + 8 Hz a1, fs 64, T 1 s")
x = tone(3, 2, 64, 1) + tone(8, 1, 64, 1)
f, a = amp(x, 64); print(show(f, a, 0, 10)); print(" power: mean x^2", np.mean(x**2), "= 2^2/2 + 1^2/2")
print("B hand DFT", {tuple(v): np.round(np.fft.fft(v), 3).tolist() for v in ([1, 0, -1, 0], [3, 1, -1, 1], [0, 1, 0, -1])})
print("C cost N^2 | N log2 N | ratio")
for N in (8, 1024, 2**20): print(N, N * N, N * int(np.log2(N)), round(N / np.log2(N), 1))
print("D square wave, height 1: amplitude of odd harmonics 4/(pi k)", [round(4 / np.pi / k, 3) for k in (1, 3, 5, 7)])
t = np.arange(1, 20000) / 40000
for K in (1, 3, 9, 49): print(" top harmonic", K, "peak", round(sum(4 / np.pi / k * np.sin(2 * np.pi * k * t) for k in range(1, K + 1, 2)).max(), 3))
print("E leakage: 10 Hz and 10.5 Hz, a1, fs 100, T 1 s")
for fr in (10, 10.5):
    for k in KINDS: print(fr, k, show(*amp(tone(fr, 1, 100, 1, -np.pi / 2), 100, periodic(k, 100)), 6, 16))
print("F weak tone 16 Hz a0.02 beside 10.5 Hz a1, dB re amplitude 1")
s, weak = tone(10.5, 1, 100, 1, -np.pi / 2), tone(16, .02, 100, 1, -np.pi / 2)
for k in KINDS:
    w = periodic(k, 100)
    for name, y in (("strong only", s), ("both", s + weak)):
        f, a = amp(y, 100, w); print(k, name, " ".join(f"{q:g}:{20*np.log10(b):.1f}" for q, b in zip(f, a) if 13 <= q <= 19))
print("G side lobes (dB), first null (bins), -3 dB width (bins)")
for k in KINDS:
    N, Z = 256, 256 * 256; W = np.abs(np.fft.rfft(periodic(k, N), Z)); W /= W[0]
    i = np.argmax(np.diff(W) > 0); print(k, round(20 * np.log10(W[i:].max()), 1), round(i / 256, 2), round(2 * np.argmax(W < 2**-.5) / 256, 2), "half-bin reading", round(W[128], 3))
print("H two tones 10 and 11 Hz, a1 each, fs 100: dense spectrum dips between them?")
for T in (.5, 1, 2, 4):
    for k in ("rect", "hann"):
        n = round(100 * T); y = tone(10, 1, 100, T, -np.pi / 2) + tone(11, 1, 100, T, -np.pi / 2)
        f, a = amp(y, 100, periodic(k, n), 20000); g = (f > 8) & (f < 13); ff, aa = f[g], a[g]
        m = [(round(ff[i], 2), round(aa[i], 2)) for i in range(1, len(aa) - 1) if aa[i] > aa[i-1] and aa[i] > aa[i+1] and aa[i] > .5]
        print(T, "s", k, "bin", 1 / T, "peaks", m)
print("I zero-padding 10.5 Hz, 1 s to 4 s"); print(show(*amp(s, 100, nfft=400), 9, 12))
print("J noise: tone 25 Hz a0.2, noise SD 0.5, fs 200, seed 42")
for T in (1, 4, 16):
    n = 200 * T; y = tone(25, .2, 200, T) + np.random.default_rng(42).normal(0, .5, n); f, a = amp(y, 200)
    i = 25 * T; o = np.delete(a[1:-1], i - 1); print(T, "s tone", round(a[i], 3), "median other bins", round(np.median(o), 3), "largest other", round(o.max(), 3))
print(" expected noise density", .25 / 100, "per Hz (one-sided)")
print("K motor 1500 rpm:", 1500 / 60, "Hz")
fs, T = 1000, 2; m = tone(25, 1, fs, T) + tone(50, .5, fs, T) + tone(75, .2, fs, T); f, a = amp(m, fs); print(show(f, a, 25, 25), show(f, a, 50, 50), show(f, a, 75, 75), "power", np.mean(m**2))
print("L order: 5 Hz then 20 Hz against reversed record")
c = np.r_[tone(5, 1, 200, 1), tone(20, 1, 200, 1)]; print(" largest difference of magnitude", np.abs(np.abs(np.fft.rfft(c)) - np.abs(np.fft.rfft(c[::-1]))).max())
f, a = amp(c, 200); print(" amplitude at 5 and 20 Hz", a[10].round(3), a[40].round(3))
print("M aliasing: 70 Hz tone sampled at 100 Hz appears at", f"{amp(tone(70,1,100,1),100)[1].argmax()} Hz")
