"""Check additional numerical examples introduced in the Part 6 draft."""

import numpy as np


def tone(rate, size, sample_rate, duration):
    """Return the sample times and a cosine of the given peak size."""
    time = np.arange(round(sample_rate * duration)) / sample_rate
    return time, size * np.cos(2 * np.pi * rate * time)


def amplitude_spectrum(samples, sample_rate):
    """Return one-sided line heights with their frequency coordinates."""
    amplitudes = np.abs(np.fft.rfft(samples)) / samples.size
    stop = -1 if samples.size % 2 == 0 else None
    amplitudes[1:stop] *= 2
    return np.fft.rfftfreq(samples.size, 1 / sample_rate), amplitudes


def main():
    for rate in (100, 200):
        for duration in (1, 2, 4):
            print(f"Capture: {rate}/s × {duration} s = {rate * duration}; edge {rate / 2:g} Hz; grid {1 / duration:g} Hz")
    assert 100 - 70 == 30
    assert np.isclose(1 / 8, 0.125)
    assert np.gcd(3, 8) == 1
    assert np.isclose(360 / 4, 90)
    assert np.isclose(0.5 - 0.5 * np.cos(0), 0)
    assert np.isclose(0.54 - 0.46 * np.cos(0), 0.08)
    assert np.isclose(1 * 0, 0)
    assert np.isclose(0.0025 * 40, 0.1)
    assert np.isclose(10 * np.log10(10), 10)
    assert np.isclose(1 / 0.0042, 238.095238)
    assert np.isclose(1 / 2, 0.5)
    assert 29.3 * 60 == 1758
    assert round(20 * np.log10(0.02)) == -34

    tone_power = 0.2**2 / 2
    noise_power = 0.5**2
    snr = tone_power / noise_power
    assert np.isclose(snr, 0.08)
    assert round(10 * np.log10(snr)) == -11
    print(f"Designed SNR: {snr:g}, {10 * np.log10(snr):.2f} dB")
    assert 5 < 1 / 0.0032 / 60 < 1 / 0.0031 / 60 < 6

    time, blue = tone(25, 1, 1000, 2)
    _, orange = tone(50, 0.5, 1000, 2)
    _, purple = tone(75, 0.2, 1000, 2)
    motor = blue + orange + purple
    target_power = np.mean(motor**2)
    _, baseline = tone(25, np.sqrt(2 * target_power), 1000, 2)
    assert np.isclose(target_power, 0.645)
    assert np.isclose(np.mean(baseline**2), target_power)
    print(f"Equal-power motor baseline: {max(baseline):.6f} peak units, both powers {target_power:.3f}")

    natural_rate = 25
    forcing_rate = 25
    assert forcing_rate / natural_rate == 1
    ring_down = blue * np.exp(-2 * time)
    freqs, amps = amplitude_spectrum(ring_down, 1000)
    peak = freqs[np.argmax(amps)]
    assert peak == natural_rate
    print(f"Ring-down: exp(−2t) × cos(2π × 25t), largest line {peak:g} Hz")

    _, base = tone(60, 1, 1000, 1)
    _, third = tone(180, 0.5, 1000, 1)
    freqs, amps = amplitude_spectrum(base + third, 1000)
    measured = [amps[np.flatnonzero(freqs == rate)[0]] for rate in (60, 180)]
    assert np.allclose(measured, [1, 0.5])
    print(f"Bench current: {measured[0]:g} A at 60 Hz, {measured[1]:g} A at 180 Hz; ratio 50%")

    time, _ = tone(5, 1, 200, 2)
    sweep_start = 5
    sweep_end = 20
    sweep_duration = 2
    slope = (sweep_end - sweep_start) / sweep_duration
    sweep = np.cos(2 * np.pi * (sweep_start * time + 0.5 * slope * time**2))
    freqs, amps = amplitude_spectrum(sweep, 200)
    inside = (freqs >= sweep_start) & (freqs <= sweep_end)
    assert np.sum(amps[inside] ** 2) > 0.9 * np.sum(amps**2)
    assert np.count_nonzero(amps[inside] > max(amps) / 2) > 5
    print(f"Sweep: {sweep_start}–{sweep_end} Hz over {sweep_duration} s; {freqs[1]:g} Hz spectral grid")


if __name__ == "__main__":
    main()
