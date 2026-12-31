"""Compute slider endpoints from the two existing Part 4 teaching simulations."""

import json

import numpy as np


time = np.arange(101) / 500
ideal = np.sin(2 * np.pi * 25 * time)
noise = np.random.default_rng(42).normal(0, 0.05, time.size)
motor = ideal + noise
hours = np.arange(144) / 6
room = 24 - 3 * np.cos(2 * np.pi * hours / 24)
room += np.random.default_rng(7).normal(0, 0.1, hours.size)


def gap(missing, signal, left, sample):
    right = left + missing + 1
    estimate = np.interp(sample, [left, right], signal[[left, right]])
    return [float(estimate), float(signal[sample] - estimate)]


def spike(height):
    window = motor[8:17].copy()
    window[4] = height
    median = np.median(window)
    return [
        float((height - window.mean()) / window.std()),
        float(window.std()),
        float(abs(height - median)),
        float(3 * 1.4826 * np.median(abs(window - median))),
    ]


def clipping(limit):
    record = motor[:21]
    return [int(np.count_nonzero(abs(record) > limit)), float(np.clip(record[15], -limit, limit))]


def scale_peak(excess):
    reference = motor.copy()
    reference[np.argmax(reference)] += excess
    low, high = reference.min(), reference.max()
    return [float(high), float(-low / (high - low)), float((motor[5] - low) / (high - low))]


def masked_slot(left, right, slot):
    return float(np.interp(slot, [left, right], motor[[left, right]]))


assert motor.size == 101 and room.size == 144
assert np.ptp(motor) > 2 and np.ptp(room) > 5
logger = room + 1 + 0.1 * hours
values = {
    "noise": [
        [
            float((ideal + gain * noise)[5]),
            float(10 * np.log10(np.mean(ideal[:100] ** 2) / np.mean((gain * noise[:100]) ** 2))),
        ]
        for gain in (0.5, 1, 2)
    ],
    "clip": [clipping(limit) for limit in (0.4, 0.8, 1.2)],
    "motor_gap": [gap(n, motor, 4, 5) for n in (1, 2, 5)],
    "room_gap": [gap(n, room, 72 - (n + 1) // 2, 72) for n in (1, 47)],
    "spike": [spike(height) for height in (1, 3, 8)],
    "offset": [[float(motor[5] + bias), float(np.ptp(motor))] for bias in (-0.5, 0.5, 1)],
    "drift": [[float(room[72] + rate * 12), float(rate * 20)] for rate in (0, 0.1, 0.2)],
    "refit": [scale_peak(excess) for excess in (0, 1)],
    "fixed_scale": (np.array([0, 6, 8], dtype=float) / np.ptp([0, 4])).tolist(),
    "room_ref": room[[0, 96, 120]].tolist(),
    "room_logger": logger[[0, 96, 120]].tolist(),
    "wearable": [masked_slot(4, 7, 5), masked_slot(4, 7, 6), float(motor[5]), float(motor[6])],
}
if __name__ == "__main__":
    print(json.dumps(values, indent=2))
