"""Independent scalar reconstruction of every archived effect, feature and assignment."""

import json
import math

import numpy as np

from experiments.cale import pivot_spruce as p
from experiments.cale import pivot_spruce_report as r


def test_ties_exclude_the_full_selected_set():
    x = r.select([0] * 512, [[0, 1, 1]] * 512)
    assert x["targets"] == list(range(32))
    assert x["controls"] == list(range(32, 64))
    assert x["cost"] == [0] * 32


def test_scalar_reconstruction_of_frozen_panel():
    d = json.loads((p.ROOT / "pivot-spruce.json").read_bytes())
    totals = [0.0] * 512
    first = [0.0] * 512
    move = [0.0] * 512
    n = 0
    for j in range(3):
        rows = json.loads((p.ROOT / f"pivot-436/spruce-{j}.json").read_bytes())["rows"]
        for i in (9, 11, 13, 15):
            row = rows[i]
            for q in range(64):
                if p.pairs()[96 + 3 * (q // 2) + j][q % 2][-1] != "C":
                    continue
                n += 1
                a, c = row["full"][q]
                for k, grid in enumerate(row["clamped"]):
                    u, v = grid[q]
                    totals[k] += (c - a) - (v - u)
                    base = row["native"][q][k]
                    first[k] += base * base
                    move[k] += (base - row["changed"][q][k]) ** 2
    assert n == 384 and d["mean"] == [x / n for x in totals]
    f = np.stack(
        [row["norm"], np.sqrt(np.array(first) / n), np.sqrt(np.array(move) / n)], axis=1
    )
    assert np.allclose(f, d["features"], rtol=1e-13, atol=0)
    top = sorted(range(512), key=lambda k: -totals[k])[:32]
    assert top == d["targets"]
    available = np.ones(512, bool)
    available[top] = False
    for k, j, cost in zip(top, d["controls"], d["cost"], strict=True):
        distances = np.square(
            np.log(np.maximum(f[k], 1e-10) / np.maximum(f, 1e-10))
        ).sum(1)
        distances[~available] = np.inf
        assert j == np.argmin(distances) and math.isclose(
            cost, distances[j], abs_tol=1e-14
        )
        available[j] = False
