"""Compute the Part 4 storyboard examples from the assigned readings and signals."""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing_values import changepoint, time_grid
from slider_values import hours, ideal, motor, noise, room, values


def describe(readings, target):
    mean = float(np.mean(readings))
    median = float(np.median(readings))
    sd = float(np.std(readings))
    q1, q3 = np.quantile(readings, [0.25, 0.75], method="linear")
    iqr = q3 - q1
    distances = np.abs(readings - median)
    mad = float(np.median(distances))
    low, high = np.min(readings), np.max(readings)
    return {
        "readings_mm_s": readings.tolist(),
        "min_max": [float(low), float(high)],
        "sum": float(np.sum(readings)),
        "mean": mean,
        "median": median,
        "mean_departures": (readings - mean).tolist(),
        "sum_squared_departures": float(np.sum((readings - mean) ** 2)),
        "sd": sd,
        "target_z": (target - mean) / sd,
        "quartiles": [float(q1), median, float(q3)],
        "iqr": float(iqr),
        "fences": [float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)],
        "median_distances": distances.tolist(),
        "mad": mad,
        "hampel_limit": 3 * 1.4826 * mad,
        "target_distance": abs(target - median),
        "five_scaled": float((5 - low) / (high - low)),
    }


def gap(source, left, right, index):
    estimated = float(np.interp(index, [left, right], source[[left, right]]))
    return {
        "endpoints": source[[left, right]].tolist(),
        "fraction": (index - left) / (right - left),
        "estimate": estimated,
        "held_back": float(source[index]),
    }


def main():
    readings = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
    extreme = readings.copy()
    extreme[-1] = 25
    signal_power = float(np.mean(ideal[:100] ** 2))
    base_noise_power = float(np.mean(noise[:100] ** 2))
    equal_power_gain = math.sqrt(signal_power / base_noise_power)
    gains = (1, math.sqrt(signal_power / (100 * base_noise_power)), equal_power_gain, 20)
    window = motor[8:17].copy()
    window[4] = 3
    reference_indices = [0, 96, 120]
    logger = room + 1 + 0.1 * hours
    results = {
        "base": describe(readings, 9),
        "extreme": describe(extreme, 25),
        "snr_slider": [
            {
                "gain": gain,
                "signal_power": signal_power,
                "noise_power": base_noise_power * gain**2,
                "db": 10 * math.log10(signal_power / (base_noise_power * gain**2)),
                "observed_peak_sample": float((ideal + gain * noise)[5]),
                "observed_first_cycle_extent": [
                    float(np.min((ideal + gain * noise)[:21])),
                    float(np.max((ideal + gain * noise)[:21])),
                ],
            }
            for gain in gains
        ],
        "motor_gap": gap(motor, 4, 6, 5),
        "noon_gap": gap(room, 48, 96, 72),
        "masked_wearable": [gap(motor, 4, 7, index) for index in (5, 6)],
        "hampel_motor_median": float(np.median(window)),
        "hampel_motor_original": float(motor[12]),
        "time_grid": time_grid(),
        "changepoint": changepoint(),
        "prior_examples": values,
        "room_check": [
            {"hour": float(hours[i]), "reference": float(room[i]), "logger": float(logger[i])}
            for i in reference_indices
        ],
        "a_motor_reference": motor[[0, 4, 5, 6, 7, 12, 15]].tolist(),
        "fixed_scale_of_25": float((25 - readings.min()) / (readings.max() - readings.min())),
        "motor_normalised_10_ms": float((motor[5] - motor.min()) / np.ptp(motor)),
        "motor_normalised_zero": float(-motor.min() / np.ptp(motor)),
        "curved_error_example": {
            "hour_10_curved": 0.01 * 10**2,
            "hour_10_straight": float(np.interp(10, [0, 20], [0, 4])),
        },
        "basic_power_example": float(np.mean(np.square([2, 0, -2, 0]))),
        "linear_example": float(np.interp(1, [0, 4], [2, 10])),
        "calibration_example": {"fixed_offset": 2, "encoder_ref": [0, 10], "encoder_raw": [2, 12]},
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
