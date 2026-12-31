"""Recompute scan contrasts from the three shards without the report's reshape."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_scanwrites as p


def read():
    y = np.full((2, len(p.ARMS), 192, 2, 2, 2, 2, 11), np.nan)
    norms = []
    for j in range(3):
        ref = json.loads((p.ROOT / f"pivot-761/chain-{j}.json").read_bytes())
        for row, (c, n) in zip(ref["rows"], p.ROWS, strict=True):
            b, h, w, q = p.Panel(c).indices(n)
            y[c, :, 96 * b + j : 96 * (b + 1) : 3, h // 2, q, :, w] = np.asarray(
                row["scores"]
            ).reshape(len(p.ARMS), 32, 2, 11)
            norms.extend(row["norms"])
    assert np.isfinite(y).all()
    return y, np.asarray(norms)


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


def key(route):
    return f"{route[0]}.{route[1]}"


def verify_goals(goal, arms, out):
    err = {k: (a - goal) ** 2 for k, a in arms.items()}
    den = err[0, 0]
    scores = {k: 1 - z.sum() / den.sum() for k, z in err.items()}
    assert out["sse"] == pytest.approx(den.sum())
    count = 0
    for k, score in scores.items():
        assert score == pytest.approx(out["scores"][key(k)]["value"], abs=1e-9)
        if k[0] < 0:
            verify_sign(err[k] - err[-k[0], -k[1]], out["control"][str(-k[0])])
            count += 1
        elif k not in ((0, 0), (63, 63)):
            contrast = out["tests"][key(k)]
            alt = err[63 - k[0], 63 - k[1]]
            verify_sign(den - 2 * err[k], contrast["over"])
            verify_sign(2 * alt - den, contrast["under"])
            verify_sign(alt - err[k], contrast["lead"])
            count += 3
    for kind, steps in (
        ("sites", [(15, 0), (48, 0), (0, 15), (0, 48)]),
        ("kinds", [(17, 17), (34, 34), (4, 4), (8, 8)]),
    ):
        delta = np.zeros(4)
        for order in permutations(range(4)):
            current = (0, 0)
            for j in order:
                nxt = tuple(a + b for a, b in zip(current, steps[j], strict=True))
                delta[j] += scores[nxt] - scores[current]
                current = nxt
        np.testing.assert_allclose(delta / 24, out["phi"][kind], atol=1e-9)
    return count


def decisions(a, b, arms, out):
    def correct(y):
        return y[..., 0] > y[..., 6]

    def unique(y):
        return np.where(y[..., 5] > y[..., 6], y[..., 3], -1)

    def flip(y):
        hits = correct(a)
        return (hits.sum(-1) == 1) & (hits != correct(y)).all(-1)

    ref = flip(b)
    assert out["goal"]["reverse"] == ref.sum()
    for i, x in arms.items():
        r = out["paths"][key(i)]
        found = flip(x)
        equal = (unique(x) == unique(b)) & (unique(x) >= 0)
        assert r["won"] == correct(x).sum()
        assert r["gained"] == (~correct(a) & correct(x)).sum()
        assert r["lost"] == (correct(a) & ~correct(x)).sum()
        assert r["ties"] == (unique(x) < 0).sum()
        assert r["new"] == (found & ~ref).sum()
        assert r["reverse"] == found.sum()
        assert r["bothMatch"] == (ref & found & equal.all(-1)).sum()

        move = (unique(a) >= 0) & (unique(b) >= 0) & (unique(a) != unique(b))
        assert r["matched"] == (move & equal).sum()
        assert r["same"] == equal.sum()


def test_scan_writes_and_losses():
    path = p.ROOT / "pivot-scanwrites.json"
    if not path.exists():
        pytest.skip("requires local artifacts")
    d = json.loads(path.read_bytes())
    y, norms = read()
    frac = np.sqrt(norms[..., 1] / norms[..., 0])
    np.testing.assert_allclose([frac.min(), frac.max()], d["normRange"])
    n = 0
    for a, part in zip(y, d["parts"], strict=True):
        tab = dict(zip(p.ARMS, a, strict=True))
        for bg, (lo, hi) in p.PAIRS.items():
            arms = {k: tab[p.label(bg, k)] for k in p.ROUTES}
            np.testing.assert_array_equal(arms[0, 0], tab[lo])
            for name, goal in (("natural", tab[hi]), ("history", arms[63, 63])):
                section = part["backgrounds"][bg][name]
                decisions(tab[lo], goal, arms, section["choices"])
                for i, metric in enumerate(("near", "far"), 1):
                    n += verify_goals(
                        goal[..., 0] - goal[..., i],
                        {k: z[..., 0] - z[..., i] for k, z in arms.items()},
                        section["metrics"][metric],
                    )
    assert n == d["tests"] == 1968


def test_full_history_wins_and_signal_subsets():
    from experiments.cale import pivot_scanwrites_report as r

    a = np.zeros(192)
    b = np.ones(192)
    arms = {k: np.full(192, int(k[0] > 0 and bool(k[0] & 1)), float) for k in p.ROUTES}
    result = r.measure(a, b, arms, np.ones((3, 192)))
    assert "15.0" in result["passed"] and "48.63" not in result["passed"]
    assert verify_goals(b, arms, result) == 123
