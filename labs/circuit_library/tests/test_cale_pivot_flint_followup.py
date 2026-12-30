"""Exploratory checks, separated from the predeclared 7,272 contrasts."""

import json

import numpy as np
from test_cale_pivot_flint_audit import samples, state

from experiments.cale import pivot_flint as p


def test_directional_imbalance_and_nonpartner_errors():
    raw = [
        json.loads((p.ROOT / f"pivot-427/flint-{j}.json").read_bytes())
        for j in range(3)
    ]
    counts = {}
    errors = []
    for g, panel in enumerate(p.PANELS):
        for j, ch in enumerate(panel):
            items = [
                v for i in range(g * 8 + 1, g * 8 + 8, 2) for v in samples(raw, i, j)
            ]
            z = state(items, g, j, None)
            a, b = z[1, 1], z[2, 1]
            clean = z[0, 0]
            counts[ch] = tuple(
                int(v.sum())
                for v in (
                    clean,
                    a,
                    b,
                    a * b,
                    clean * (z[1, 2] < 0),
                    clean * (z[2, 2] < 0),
                )
            )
            if g == 0:
                edited = state(items, g, j, "tight.2", "own")
                for n in np.flatnonzero(a * (1 - edited[1, 0])):
                    row, r, *_ = items[n]
                    other = row["reader"]["live"]["other"]
                    assert (
                        edited[1, 3, n] == 64
                        and other["values"][r][0] > other["values"][r][1]
                    )
                    winner = chr(other["top"][r][0] + 33)
                    word = next(w for w in p.pairs()[n % 96] if w[-1] == ch)
                    errors.append((p.FRAMES[2 * (n // 96) + 1][:2], word, winner))
    # Original correct, live/held switches, overlap, and pair-only inversions on originally correct inputs.
    assert counts == {
        "B": (383, 348, 333, 326, 354, 346),
        "D": (381, 228, 243, 187, 233, 251),
        "J": (373, 235, 139, 131, 263, 156),
        "E": (381, 115, 28, 27, 136, 52),
        "A": (368, 352, 111, 111, 363, 118),
        "C": (380, 13, 0, 0, 18, 0),
    }
    assert errors == [
        (("copy", "Answer"), x, y)
        for x, y in (("AQTRGB", "R"), ("QYAKVB", "V"), ("QJPUOB", "O"), ("JLVKUB", "U"))
    ]
