"""Independent checks using labels, rank events and all 120 switching orders."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_writebridge_report as r

p = r.p


def test_complementary_assignment_rejects_one_incorrect_leaf():
    t = {k: np.zeros((1,)) for k in p.ARMS}
    r.v.endpoints(t)
    for key in ("undo", "m0", "m15", "m31", "early", "no_v61"):
        t[key + ".native"][0] = 1
        with pytest.raises(ValueError):
            r.v.endpoints(t)
        t[key + ".native"][0] = 0


def test_an_accurate_partial_read_is_not_a_complete_reversal():
    a = np.zeros((192, 1))
    b = a + 1
    c = {k: a + int("v62" in v) for k, v in p.MODES.items()}
    d = {k: b - x for k, x in c.items()}
    c["m1"] = b * 0.65
    d["m1"] = b * 0.35
    c["rot1"] = a
    d["rot1"] = b
    m = r.metric(a, b, c, d, np.ones((1, 192)))
    assert m["forward"]["scores"]["m1"]["value"] == pytest.approx(0.8775)
    assert m["swapped"]["m1"]["value"] == pytest.approx(0.51)
    d["m1"] = b * 0.4
    m = r.metric(a, b, c, d, np.ones((1, 192)))
    assert m["reverse"]["scores"]["m1"]["value"] > 0.5
    assert not m["tests"]["m1"]["pass"]


def test_different_roles_of_one_stem_do_not_multiply_independent_cases():
    a = np.zeros((192, 3, 9))
    a[..., 5] = 1
    b = a.copy()
    b[1, :, 3] = 1
    changed = b.copy()
    changed[1, 2, 6] = 1
    f = {k: changed for k in p.MODES}
    rev = {k: a for k in p.MODES}
    f["m3"] = b
    got, _ = r.behavior(a, b, f, rev)
    assert got["moves"] == [3, 1] and got["mutual"]["m1"]["matched"] == [2, 1]
    assert got["edits"]["m3-m1"]["forward"]["gained"] == [1, 1]
    assert got["rows"]["forward"]["m1"]["added"] == [0, 0]


def signs(t, z):
    x = z.reshape(192, -1).sum(1)
    n = int((x != 0).sum())
    k = int((x > 0).sum())
    prob = sum(comb(n, j) for j in range(n - k + 1)) / 2**n
    assert (t["positive"], t["negative"]) == (k, n - k)
    assert t["p"] == pytest.approx(prob, rel=1e-9, abs=0)
    np.testing.assert_allclose(t["means"], x.reshape(2, 96).mean(1), atol=1e-10)
    assert t["pass"] == bool(min(t["means"]) > 0 and prob < 0.025 / 4096)


def score(m, x, y, c, d):
    delta = y - x
    e = delta**2

    def verify(rec, z):
        assert rec["value"] == pytest.approx(1 - z.sum() / e.sum(), abs=1e-9)

    n = 0
    for side, goal, opts in (("forward", y, c), ("reverse", x, d)):
        doc = m[side]
        err = {k: (z - goal) ** 2 for k, z in opts.items()}
        for key, a in err.items():
            verify(doc["scores"][key], a)
        dist = np.array([err["m" + str(i)].sum() for i in range(32)])
        marg = np.zeros(5)
        for order in permutations(range(5)):
            before = 0
            for j in order:
                after = before + 2**j
                marg[j] += dist[before] - dist[after]
                before = after
        np.testing.assert_allclose(marg / (120 * e.sum()), doc["order"], atol=1e-9)
        for i in (1, 2, 3, 5, 7, 11, 15):
            tests = doc["tests"]["m" + str(i)]
            a, b = err["m" + str(i)], err["m" + str(31 - i)]
            signs(tests["over"], e - 2 * a)
            signs(tests["under"], 2 * b - e)
            signs(tests["lead"], b - a)
            n += 3
            if i in (1, 3, 7):
                signs(tests["rotation"], err[f"rot{i}"] - a)
                n += 1
        for label, test in doc["increments"].items():
            a, b = label.split("-")
            signs(test, err[b] - err[a])
            n += 1
    for k in p.MODES:
        failure = (delta - (c[k] - d[k])) ** 2
        verify(m["swapped"][k], failure)
        if k in m["tests"]:
            signs(m["tests"][k], e - 2 * failure)
            n += 1
    return n


def read():
    y = np.full((2, len(p.ARMS), 192, 2, 2, 2, 2, 9), np.nan)
    for j in range(3):
        raw = json.loads((p.ROOT / f"pivot-796/chain-{j}.json").read_bytes())
        for row, (c, n) in zip(raw["rows"], p.ROWS, strict=True):
            b, h, w, q = p.Panel(c).indices(n)
            y[c, :, 96 * b + j : 96 * (b + 1) : 3, h // 2, q, :, w] = np.array(
                row["scores"]
            ).reshape(len(p.ARMS), 32, 2, 9)
    assert np.isfinite(y).all()
    return y


def counts(v):
    return [np.count_nonzero(v), np.count_nonzero(v.reshape(192, -1).any(1))]


def test_all_scores_choices_and_complements():
    path = p.ROOT / "pivot-writebridge.json"
    if not path.exists():
        pytest.skip("requires original 796 data")
    doc = json.loads(path.read_bytes())
    n = 0
    moves = []

    def best(x):
        return np.where(x[..., 5] == x[..., 6], -1, x[..., 3])

    for part, z in zip(doc["parts"], read(), strict=True):
        v = dict(zip(p.ARMS, z, strict=True))
        r.v.endpoints(v)
        for bg, (lo, hi) in p.PAIRS.items():
            row = part[bg]
            a, b = v[lo], v[hi]
            x, y = best(a), best(b)
            move = (x != -1) & (y != -1) & (x != y)
            moves.append(move)
            ch = row["choices"]
            assert counts(move) == ch["moves"]
            f, g = ({k: v[k + "." + q] for k in p.MODES} for q in (lo, hi))
            for k in p.MODES:
                u, h = best(f[k]), best(g[k])
                same = (u == y) & (h == x) & move
                assert ch["mutual"][k]["matched"] == counts(same)
                for name, start, end, out in (
                    ("forward", x, y, u),
                    ("reverse", y, x, h),
                ):
                    q = ch["rows"][name][k]
                    assert counts(move & (out == end)) == q["matched"]
                    assert (
                        counts(~move & (start != out) & (out >= 0) & (start >= 0))
                        == q["added"]
                    )
                    assert counts(out < 0) == q["ties"]
            for label, j in (("near", 1), ("far", 2)):

                def gap(z, col=j):
                    return z[..., 0] - z[..., col]

                n += score(
                    row["metrics"][label],
                    gap(a),
                    gap(b),
                    {k: gap(t) for k, t in f.items()},
                    {k: gap(t) for k, t in g.items()},
                )
    assert n == doc["tests"] == 568
    assert counts(np.stack(moves, 1)) == doc["changes"]
    assert "m31" in doc["exact"] and doc["suffixComparisons"] == 33792
