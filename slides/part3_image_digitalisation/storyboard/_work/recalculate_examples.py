"""Recalculate the storyboard examples using the original leaf slide as input."""
from collections import Counter
from fractions import Fraction
from math import floor
import json
from pathlib import Path


def count_levels(image):
    return dict(sorted(Counter(value for row in image for value in row).items()))


def clip(value):
    return min(255, max(0, value))


def map_levels(image, transform):
    return [[transform(value) for value in row] for row in image]


def recalculate(draft):
    cover = next(slide for slide in draft["slides"] if slide["id"] == "images-as-signals")
    source = cover["data"].split(":", 1)[1].strip().removesuffix(".")
    leaf = [[int(value) for value in row.split(", ")] for row in source.split(" / ")]
    assert len(leaf) == 8 and all(len(row) == 8 for row in leaf)
    assert all(0 <= value <= 255 for row in leaf for value in row)
    assert leaf[3][3:5] == [16, 208] and leaf[4][3] == 176

    crop = [row[2:6] for row in leaf[2:6]]
    odd_sites = [row[::2] for row in leaf[::2]]
    levels = count_levels(leaf)
    quantised = map_levels(leaf, lambda value: value // 64)
    brighter = map_levels(leaf, lambda value: clip(value + 64))
    contrast = map_levels(leaf, lambda value: clip(128 + 2 * (value - 128)))
    stretch = map_levels(leaf, lambda value: floor(255 * Fraction(value - 16, 208 - 16) + Fraction(1, 2)))
    mask = map_levels(leaf, lambda value: int(value >= 160))
    enlarged = [
        [value for value in row for _ in range(2)]
        for row in crop
        for _ in range(2)
    ]

    assert levels == {16: 41, 144: 9, 176: 10, 208: 4}
    assert count_levels(crop) == {16: 1, 144: 3, 176: 8, 208: 4}
    assert count_levels(odd_sites) == {16: 10, 144: 3, 176: 1, 208: 2}
    assert count_levels(quantised) == {0: 41, 2: 19, 3: 4}
    assert count_levels(brighter) == {80: 41, 208: 9, 240: 10, 255: 4}
    assert count_levels(contrast) == {0: 41, 160: 9, 224: 10, 255: 4}
    assert count_levels(stretch) == {0: 41, 170: 9, 213: 10, 255: 4}
    assert count_levels(mask) == {0: 50, 1: 14}
    assert crop[1][1] == 16 and enlarged[2][2:4] == [16, 16] and enlarged[3][2:4] == [16, 16]
    assert Fraction(16, 8) == 2 and Fraction(2, Fraction(16, 16)) == 2
    assert 2 ** 8 == 256 and 2 ** 12 == 4096 and 256 // (2 ** 2) == 64
    assert 8 * 8 * 1 * 8 == 512 and 512 // 8 == 64 and 16 * 16 * 1 * 8 // 8 == 256
    assert 4 / 2 == 2 and 2 * 2 * 2 == 8 and 550 - 500 == 50
    return {
        "full_counts": levels,
        "crop_counts": count_levels(crop),
        "odd_site_counts": count_levels(odd_sites),
        "quantised_counts": count_levels(quantised),
        "offset_counts": count_levels(brighter),
        "gain_counts": count_levels(contrast),
        "stretch_counts": count_levels(stretch),
        "mask_counts": count_levels(mask),
    }


if __name__ == "__main__":
    draft_path = Path(__file__).resolve().parents[1] / "draft.json"
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    print(json.dumps(recalculate(draft), indent=2))
