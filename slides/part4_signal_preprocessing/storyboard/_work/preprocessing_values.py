"""Reproduce the time-grid and changepoint storyboard values from signals A and B."""

import json

import numpy as np

from slider_values import hours, motor, noise, room


def time_grid():
    indices = np.arange(70, 75)
    grid_minutes = np.rint(hours[indices] * 60).astype(int)
    acquisition_minutes = grid_minutes.copy()
    acquisition_minutes[indices == 72] += 5
    readings = room[indices]
    estimates = np.interp(grid_minutes, acquisition_minutes, readings)
    return {
        "grid_minutes": grid_minutes.tolist(),
        "acquisition_minutes": acquisition_minutes.tolist(),
        "interval_minutes": np.diff(acquisition_minutes).tolist(),
        "observations_deg_c": readings.tolist(),
        "regular_grid_deg_c": estimates.tolist(),
        "noon_fraction": float(
            (grid_minutes[2] - acquisition_minutes[1]) / np.diff(acquisition_minutes)[1]
        ),
    }


def changepoint():
    # Use A's noise before the switch and A itself starting at the switch.
    off = noise[:-1]
    running = motor
    combined = np.concatenate((off, running))
    sample_ms = 2
    records = {"off": off, "running": running, "combined": combined}
    return {
        "switch_ms": int(np.arange(combined.size)[off.size] * sample_ms),
        "last_ms": int((combined.size - 1) * sample_ms),
        "samples": {name: int(record.size) for name, record in records.items()},
        "mean_m_s2": {name: float(np.mean(record)) for name, record in records.items()},
        "sd_m_s2": {name: float(np.std(record)) for name, record in records.items()},
    }


if __name__ == "__main__":
    print(json.dumps({"time_grid": time_grid(), "changepoint": changepoint()}, indent=2))
