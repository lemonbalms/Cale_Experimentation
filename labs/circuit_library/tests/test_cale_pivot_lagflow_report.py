"""Recalculate choices, sign tails, and factor contributions independently."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_lagflow as p
from experiments.cale import pivot_lagflow_report as r


def test_factor_endpoints_match_reversed_masks():
    a = np.zeros((2, 4, 4, 2, 6))
    a[..., 2] = 2
    a[:, 1:, ..., 4:] = 1
    flat = a.reshape(32, 2, 6)
    assert r.v.audit(flat).shape == a.shape
    q = r.v.local_geometry(a[None])[0]
    assert q["cells"][1]["cosine"] == 0.5
    assert q["cells"][3]["projection"] == 1
    for i, j, x in [(0, 4, 1), (6, 2, 1), (8, 3, 5), (5, 4, 2.5)]:
        b = flat.copy()
        b[i, 0, j] = x
        with pytest.raises(ValueError):
            r.v.audit(b)


def test_composed_transfer_requires_reversing_both_directions():
    draws = np.ones((2, 192))
    low = np.zeros((192, 2))
    high = low + 2
    a = {k: low for k in p.MODES}
    b = {k: high for k in p.MODES}
    a["lag"] = high
    u = r.paired(low, high, a, b, draws)
    assert u["swapped"]["lag"]["value"] == 0
    b["lag"] = low
    u = r.paired(low, high, a, b, draws)
    assert u["swapped"]["lag"]["value"] == 1
    assert u["tests"]["lag"]["pass"]
    assert u["D"]["reload"]["value"] == 0


def test_causal_order_average_accounts_for_interaction():
    scores = {f"m{i}": {"value": float(bool(i & 1) and bool(i & 8))} for i in range(16)}
    assert r.average(scores) == pytest.approx([0.5, 0, 0, 0.5])


def read():
    y = np.full((2, len(p.ARMS), 192, 2, 2, 2, 2, 9), np.nan)
    sums = np.zeros((2, 4, 2), int)
    for j in range(3):
        raw = json.loads((p.ROOT / f"pivot-786/chain-{j}.json").read_bytes())
        for row, (c, n) in zip(raw["rows"], p.ROWS, strict=True):
            b, h, w, q = p.Panel(c).indices(n)
            y[c, :, 96 * b + j : 96 * (b + 1) : 3, h // 2, q, :, w] = np.asarray(
                row["scores"]
            ).reshape(len(p.ARMS), 32, 2, 9)
            for pos, counts in enumerate(row["counts"]):
                raw_counts = np.asarray(counts)[..., 0]
                assert np.array_equal(raw_counts, raw_counts.astype(int))
                sums[pos // 16, pos // 4 % 4] += raw_counts.astype(int)
    assert np.isfinite(y).all()
    return y, sums


def verify(t, z):
    a = z.reshape(192, -1).sum(1)
    n = int((a != 0).sum())
    k = int((a > 0).sum())
    val = sum(comb(n, j) for j in range(n - k + 1)) / 2**n
    assert (t["positive"], t["negative"]) == (k, n - k)
    assert t["p"] == pytest.approx(val, rel=1e-9, abs=0)
    m = a.reshape(2, 96).mean(1)
    np.testing.assert_allclose(t["means"], m, atol=1e-10)
    assert t["pass"] == bool(min(m) > 0 and val < 0.025 / 4096)


def verify_choice(a, b, x, y, v):
    def unique(z):
        return np.where(z[..., 5] > z[..., 6], z[..., 3], -1)

    def win(z):
        return (z[..., 0] == z[..., 5]) & (unique(z) != -1)

    def move(u, v):
        return (u >= 0) & (v >= 0) & (u != v)

    def flip(u, v):
        return (win(u).sum(-1) == 1) & (win(u) != win(v)).all(-1)

    m, n, l, h = map(unique, (a, b, x, y))
    valid = move(m, n)
    actual = move(l, h)
    same = (m == l) & (n == h)
    assert v["matched"] == (valid & same).sum()
    assert v["added"] == (~valid & actual).sum()
    assert v["moves"] == actual.sum()
    assert v["bothMatch"] == (same.all(-1) & flip(a, b) & flip(x, y)).sum()
    assert v["ties"] == (h < 0).sum()
    assert v["lostLow"] == (win(a) & ~win(x)).sum()
    assert v["gainedLow"] == (win(x) & ~win(a)).sum()
    return (win(a) & ~win(x)).reshape(2, 96, -1).sum(1).max()


def directed(a, b, arms, doc):
    tests = doc["tests"]
    count = 0
    for name, target in (("natural", b), ("row", arms["m15"])):
        den = (target - a) ** 2
        errors = {k: (x - target) ** 2 for k, x in arms.items() if k not in p.PHYSICAL}
        gain = {k: float(1 - z.sum() / den.sum()) for k, z in errors.items()}
        for k, v in gain.items():
            assert doc[name]["scores"][k]["value"] == pytest.approx(v, abs=1e-9)
        avg = np.zeros(4)
        for order in permutations(range(4)):
            bits = 0
            for j in order:
                nxt = bits | (1 << j)
                avg[j] += (gain[f"m{nxt}"] - gain[f"m{bits}"]) / 24
                bits = nxt
        np.testing.assert_allclose(avg, doc[name]["average"], atol=1e-9)
        for x, y in (("m5", "m10"), ("m10", "m5")):
            row = tests[name + x]
            verify(row["over"], den - 2 * errors[x])
            verify(row["under"], 2 * errors[y] - den)
            verify(row["lead"], errors[y] - errors[x])
            count += 3
        verify(tests[name + "lag"]["over"], den - 2 * errors["lag"])
        verify(tests[name + "lag"]["turn"], errors["turn"] - errors["lag"])
        count += 2
    return count


def check_scores(a, b, f, rev, doc, j):
    def g(z):
        return z[..., 0] - z[..., j]

    x, y = g(a), g(b)
    u, v = ({k: g(t) for k, t in series.items()} for series in (f, rev))
    num = directed(x, y, u, doc["forward"]) + directed(y, x, v, doc["reverse"])
    delta = y - x
    den = delta**2
    paired = doc["paired"]
    for k in p.MODES:
        z = v[k] - u[k]
        if k in p.PHYSICAL:
            assert paired["D"][k]["value"] == pytest.approx(
                1 - (z**2).sum() / den.sum(), abs=1e-9
            )
            assert paired["T"][k]["value"] == pytest.approx(
                1 - ((z - delta) ** 2).sum() / den.sum(), abs=1e-9
            )
            if k != "reload":
                verify(paired["tests"][k], den - 2 * z**2)
                num += 1
        else:
            assert paired["swapped"][k]["value"] == pytest.approx(
                1 - ((z + delta) ** 2).sum() / den.sum(), abs=1e-9
            )
            if k == "lag":
                verify(paired["tests"][k], den - 2 * (z + delta) ** 2)
                num += 1
    return num


def test_every_trajectory_against_independent_reduction():
    path = p.ROOT / "pivot-lagflow.json"
    if not path.exists():
        pytest.skip("rebuild the raw measurements first")
    doc = json.loads(path.read_bytes())
    y, counts = read()
    total = 0
    for z in doc["geometry"]:
        layer = p.LEVELS.index(z["layer"])
        col = 0 if z["field"] == "key" else 1
        assert [x["mismatches"] for x in z["cells"]] == counts[layer, :, col].tolist()
    for part, block in zip(doc["parts"], y, strict=True):
        table = dict(zip(p.ARMS, block, strict=True))
        for bg, (lo, hi) in p.PAIRS.items():
            row = part["backgrounds"][bg]
            a, b = table[lo], table[hi]
            fwd, rev = ({k: table[f"{k}.{arm}"] for k in p.MODES} for arm in (lo, hi))
            for k in p.PHYSICAL:
                maximum = verify_choice(a, b, fwd[k], rev[k], row["cuts"][k])
                assert maximum == row["damage"][k]["lostMax"]
            for side, h, g, arms in (("forward", a, b, fwd), ("reverse", b, a, rev)):
                for name, target in (("natural", g), ("row", arms["m15"])):
                    for k, x in row[side][name]["routes"].items():
                        verify_choice(h, target, h, arms[k], x)
            for metric, j in (("near", 1), ("far", 2)):
                total += check_scores(a, b, fwd, rev, row["metrics"][metric], j)
    assert total == doc["tests"] == 288
