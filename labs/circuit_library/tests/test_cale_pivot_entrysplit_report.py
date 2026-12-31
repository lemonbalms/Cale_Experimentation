"""Independent reconstruction of paired samples, strict flips, and all 944 tests."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_entrysplit_view as view

r = view.r
p = r.p


def test_only_strict_flips_count_and_extras_are_not_double_counted():
    x = np.zeros((192, 3, 9))
    x[..., 5] = 1
    y = x.copy()
    y[0, :, 3] = 1
    f = y.copy()
    f[0, 0, 6] = 1
    f[1, 1, 3] = 1
    z = x.copy()
    z[1, 1, 3] = 1
    a, _ = r.choices(x, y, dict.fromkeys(p.MODES, f), dict.fromkeys(p.MODES, z))
    assert a["moves"] == [3, 1] and a["rows"]["m7"]["matched"] == [2, 1]
    assert a["rows"]["m7"]["added"] == [1, 1]
    assert a["tests"]["m7-rot7"]["positive"] == 0


def test_fails_if_crossed_complement_is_corrupted():
    z = {k: np.zeros(3) for k in p.ARMS}
    r.verifier.endpoints(z, p)
    z["m7.native"][2] = 1
    with pytest.raises(ValueError):
        r.verifier.endpoints(z, p)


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
        for i in p.FOCUS:
            tests = doc["tests"]["m" + str(i)]
            a, b = err["m" + str(i)], err["m" + str(31 - i)]
            signs(tests["over"], e - 2 * a)
            signs(tests["under"], 2 * b - e)
            signs(tests["lead"], b - a)
            n += 3
            if i in (1, 3, 4, 7, 8, 11, 12, 15):
                signs(tests["turn"], err[f"rot{i}"] - a)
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
        raw = json.loads((p.ROOT / f"pivot-806/chain-{j}.json").read_bytes())
        for row, (c, n) in zip(raw["rows"], p.ROWS, strict=True):
            b, h, w, q = p.Panel(c).indices(n)
            y[c, :, 96 * b + j : 96 * (b + 1) : 3, h // 2, q, :, w] = np.array(
                row["scores"]
            ).reshape(len(p.ARMS), 32, 2, 9)
    assert np.isfinite(y).all()
    return y


def counts(v):
    return [np.count_nonzero(v), np.count_nonzero(v.reshape(192, -1).any(1))]


def test_complete_reconstruction():
    file = p.ROOT / "pivot-entrysplit.json"
    if not file.exists():
        pytest.skip("requires measurements for 806")
    doc = json.loads(file.read_bytes())
    n = 0
    moves = []

    def best(z):
        return np.where(z[..., 5] > z[..., 6], z[..., 3], -1)

    for i, z in enumerate(read(), 1):
        v = dict(zip(p.ARMS, z, strict=True))
        for bg, (a, b) in p.PAIRS.items():
            x, y = best(v[a]), best(v[b])
            m = (x >= 0) & (y >= 0) & (x != y)
            moves.append(m)
            row = doc["cells"][str(i) + bg]
            f, d = ({k: v[k + "." + j] for k in p.MODES} for j in (a, b))
            c = row["choices"]
            assert c["moves"] == counts(m)
            util = {}
            for k, z0 in c["rows"].items():
                u, h = best(f[k]), best(d[k])
                hit = m & (u == y) & (h == x)
                add = ~m & (
                    ((x >= 0) & (u >= 0) & (u != x)) | ((y >= 0) & (h >= 0) & (h != y))
                )
                assert counts(hit) == z0["matched"] and counts(add) == z0["added"]
                util[k] = hit.astype(int) - add
                for way, g in (("forward", f[k]), ("reverse", d[k])):
                    assert z0[way]["wins"] == (g[..., 0] > g[..., 6]).sum()
            for key, test in c["tests"].items():
                first, second = key.split("-")
                signs(test, util[first] - util[second])
                n += 1
            for lab, j in (("near", 1), ("far", 2)):

                def gap(s, index=j):
                    return s[..., 0] - s[..., index]

                n += score(
                    row["metrics"][lab],
                    gap(v[a]),
                    gap(v[b]),
                    {k: gap(g) for k, g in f.items()},
                    {k: gap(g) for k, g in d.items()},
                )
    assert n == 944 == doc["tests"]
    assert counts(np.stack(moves, 1)) == doc["changes"]
    assert doc["suffixComparisons"] == 24576
    assert view.tabulate(doc) == (p.ROOT / "PIVOT_ENTRYSPLIT_TABLES.md").read_text()


def test_exploratory_remaining_disagreements_when_only_row_62_is_held_back():
    """Post hoc breakdown. Keep all original tests and tie penalties in place."""
    if not (p.ROOT / "pivot-entrysplit.json").exists():
        pytest.skip("requires measurements for 806")
    masks = []
    for panel in read():
        a = dict(zip(p.ARMS, panel, strict=True))
        for start, end in p.PAIRS.values():
            raw = [a[k] for k in (start, end, "m27." + start, "m27." + end)]
            x, y, f, b = [np.where(z[..., 5] == z[..., 6], -1, z[..., 3]) for z in raw]
            tied = (x < 0) | (y < 0)
            changed = ~tied & (x != y)
            missed = changed & ((f != y) | (b != x))
            added = ~changed & (
                ((f >= 0) & (x >= 0) & (f != x)) | ((b >= 0) & (y >= 0) & (b != y))
            )
            assert not np.any(missed & (((f >= 0) & (f != y)) | ((b >= 0) & (b != x))))
            masks.append(
                [
                    changed,
                    missed,
                    missed & (f < 0),
                    missed & (b < 0),
                    added,
                    added & tied,
                    added & ~tied,
                ]
            )
    data = np.stack(masks, axis=2)
    assert data.shape[:3] == (7, 192, 4)
    assert [counts(x) for x in data] == [
        [86, 39],
        [6, 6],
        [4, 4],
        [2, 2],
        [11, 11],
        [5, 5],
        [6, 6],
    ]


def test_all_grid_entries_visible():
    text = (p.ROOT / "PIVOT_ENTRYSPLIT_TABLES.md").read_text()
    for key in p.MODES:
        assert text.count(f"\n| {key} |") == 1
