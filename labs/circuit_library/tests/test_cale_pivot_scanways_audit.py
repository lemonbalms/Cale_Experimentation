"""Recompute scan contrasts from the three shards without the report's reshape."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_scanways as p


def read():
    y = np.full((2, len(p.ARMS), 192, 2, 2, 2, 2, 11), np.nan)
    taps = np.zeros((3, 2, 3), dtype=int)
    for j in range(3):
        ref = json.loads((p.ROOT / f"pivot-749/chain-{j}.json").read_bytes())
        for row, (c, n) in zip(ref["rows"], p.ROWS, strict=True):
            b, h, w, q = p.Panel(c).indices(n)
            y[c, :, 96 * b + j : 96 * (b + 1) : 3, h // 2, q, :, w] = np.asarray(
                row["scores"]
            ).reshape(len(p.ARMS), 32, 2, 11)
            taps += np.asarray(row["taps"]).reshape(3, 2, 3)
    assert np.isfinite(y).all()
    return y, taps


def verify_sign(a, doc):
    t = a.reshape(192, -1).sum(1)
    size = int((t != 0).sum())
    pos = int((t > 0).sum())
    prob = sum(comb(size, i) for i in range(size - pos + 1)) / 2**size
    means = [t[:96].mean(), t[96:].mean()]
    assert doc["positive"] == pos and doc["negative"] == size - pos
    assert doc["p"] == pytest.approx(prob, rel=1e-9, abs=0)
    np.testing.assert_allclose(doc["means"], means, rtol=1e-9, atol=1e-10)
    assert doc["pass"] == bool(prob < 0.025 / 16384 and min(means) > 0)


def verify_goals(origin, high, arms, out):
    n = 0
    for tag, goal, bits in (
        ("natural", high, 63),
        ("no34", high, 60),
        ("pair", arms[60], 60),
        ("triple", arms[63], 63),
    ):
        z = out[tag]
        den = (origin - goal) ** 2
        err = {i: (a - goal) ** 2 for i, a in enumerate(arms) if i & bits == i}
        value = {i: 1 - r.sum() / den.sum() for i, r in err.items()}
        assert den.sum() == pytest.approx(z["sse"])
        expected = []
        for i, a in err.items():
            assert value[i] == pytest.approx(
                z["values"][str(i)]["value"], rel=1e-9, abs=1e-11
            )
            if i in (0, bits):
                continue
            check = z["tests"][str(i)]
            b = err[bits ^ i]
            verify_sign(den - 2 * a, check["over"])
            verify_sign(2 * b - den, check["under"])
            verify_sign(b - a, check["lead"])
            n += 3
            if all(v["pass"] for v in check.values()):
                expected.append(i)
        assert expected == z["passed"]
        if bits == 63:
            changes = np.zeros(6)
            for order in permutations(range(6)):
                m = 0
                for j in order:
                    nxt = m | (1 << j)
                    changes[j] += value[nxt] - value[m]
                    m = nxt
            np.testing.assert_allclose(changes / 720, z["phi"], atol=1e-10)
    return n


def decisions(a, b, arms, out):
    def correct(y):
        return y[..., 0] > y[..., 6]

    def unique(y):
        return np.where(y[..., 5] > y[..., 6], y[..., 3], -1)

    def flip(y):
        hits = correct(a)
        return (hits.sum(-1) == 1) & (hits != correct(y)).all(-1)

    ref = flip(b)
    assert out["base"]["reverse"] == ref.sum()
    for i, x in enumerate(arms):
        r = out["paths"][str(i)]
        found = flip(x)
        equal = (unique(x) == unique(b)) & (unique(x) >= 0)
        assert r["won"] == correct(x).sum()
        assert r["gained"] == (~correct(a) & correct(x)).sum()
        assert r["lost"] == (correct(a) & ~correct(x)).sum()
        assert r["ties"] == (unique(x) < 0).sum()
        assert r["new"] == (found & ~ref).sum()
        assert r["reverse"] == found.sum()
        assert r["matched"] == (ref & found & equal.all(-1)).sum()


def test_causal_filter_contrasts_and_choices():
    path = p.ROOT / "pivot-scanways.json"
    if not path.exists():
        pytest.skip("requires local artifacts")
    doc = json.loads(path.read_bytes())
    y, taps = read()
    assert doc["taps"] == taps.tolist()
    n = 0
    for a, part in zip(y, doc["parts"], strict=True):
        tab = dict(zip(p.ARMS, a, strict=True))
        for k, (low, high) in p.PAIRS.items():
            obj = part["backgrounds"][k]
            home, target = tab[low], tab[high]
            arms = [tab[f"{k}.{i}"] for i in range(64)]
            assert np.array_equal(home, arms[0])
            decisions(home, target, arms, obj["choices"])
            for j, name in ((1, "near"), (2, "far")):
                first, last, *changes = [
                    z[..., 0] - z[..., j] for z in [home, target, *arms]
                ]
                n += verify_goals(first, last, changes, obj["metrics"][name])
    assert n == doc["tests"] == 3648
