"""Rebuild the paired evidence without the report's array layout or estimators."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_lagtap as p
from experiments.cale import pivot_lagtap_report as r


def test_bad_control_and_archive_rejected():
    a = np.empty((4, 6, 2, 3), int)
    a[:] = [64, 1, 1]
    a[:, 2] = 0
    r.v.audit(a)
    for i, value in ((2, [1, 0, 1]), (1, [62, 1, 1]), (5, [65, 1, 2])):
        b = a.copy()
        b[1, i, 1] = value
        with pytest.raises(ValueError):
            r.v.audit(b)


def test_matched_pair_requires_both_final_choices_and_unique_winners():
    def values(ids):
        x = np.zeros((192, 1, 1, 1, 2, 9))
        x[..., 3] = ids
        x[..., 5] = 3
        x[..., 6] = 2
        return x

    x = values([3, 4])
    y = values([5, 4])
    assert r.compare(x, y, x, y)["exactMoves"]
    assert not r.compare(x, y, values([6, 4]), y)["matched"]
    assert not r.compare(x, y, x, values([5, 6]))["exactMoves"]
    q = y.copy()
    q[..., 0, 6] = 3
    assert not r.compare(x, y, x, q)["matched"]


def read():
    y = np.full((2, len(p.ARMS), 192, 2, 2, 2, 2, 9), np.nan)
    sums = np.zeros((2, 2, 6, 2), int)
    for j in range(3):
        raw = json.loads((p.ROOT / f"pivot-771/chain-{j}.json").read_bytes())
        for row, (c, n) in zip(raw["rows"], p.ROWS, strict=True):
            b, h, w, q = p.Panel(c).indices(n)
            y[c, :, 96 * b + j : 96 * (b + 1) : 3, h // 2, q, :, w] = np.asarray(
                row["scores"]
            ).reshape(len(p.ARMS), 32, 2, 9)
            for pos, counts in enumerate(row["counts"]):
                sums[pos // 2, pos % 2] += np.asarray(counts)[..., 0]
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


def checks(tab, lo, hi, bg, doc, c):
    def f(k):
        return tab[k][..., 0] - tab[k][..., c]

    ref = f(hi) - f(lo)
    energy = ref**2
    d = {}
    err = {}
    for arm in p.CUTS:
        diff = f(arm + "." + hi) - f(arm + "." + lo)
        d[arm] = energy - diff**2
        err[arm] = (diff - ref) ** 2
        for k, v in (("D", d[arm]), ("T", energy - err[arm])):
            assert doc["scores"][k][arm]["value"] == pytest.approx(
                v.sum() / energy.sum(), abs=1e-9
            )
    t = {}
    for arm in ("row", "all"):
        val = d[arm + "1"]
        t[arm + "Over"] = 2 * val - energy
        for j in ("0", "2", "3"):
            t[arm + j] = val - d[arm + j]
    for a, b in (("row1", "rest"), ("L36", "L38"), ("key", "value")):
        t[a + "Lead"] = d[a] - d[b]
        t[b + "Lead"] = d[b] - d[a]
    t["rescueOver"] = energy - 2 * err["rest"]
    t["rescueLead"] = err["all1"] - err["rest"]
    t["turn"] = err["turn"]
    for name, goal in (("natural", f(hi)), ("history", f(bg + ".63"))):
        e = (goal - f(lo)) ** 2
        q = {i: (f(f"{bg}.{i}") - goal) ** 2 for i in p.HISTORY}
        for i, v in q.items():
            assert doc["scores"][name][str(i)]["value"] == pytest.approx(
                1 - v.sum() / e.sum(), abs=1e-9
            )
        for i in (12, 51, 48, 15):
            t[name + str(i) + "Over"] = e - 2 * q[i]
            t[name + str(i) + "Under"] = 2 * q[63 - i] - e
            t[name + str(i) + "Lead"] = q[63 - i] - q[i]
        t[name + "Rotate"] = q[-51] - q[51]
    assert t.keys() == doc["tests"].keys()
    for k, z in t.items():
        verify(doc["tests"][k], z)
    return len(t)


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


def test_direct_and_behavioral_evidence():
    f = p.ROOT / "pivot-lagtap.json"
    if not f.exists():
        pytest.skip("requires local trajectories")
    doc = json.loads(f.read_bytes())
    y, counts = read()
    np.testing.assert_array_equal(counts, doc["sums"])
    assert not counts[:, :, 2].any()
    total = 0
    for z, section in zip(y, doc["parts"], strict=True):
        tab = dict(zip(p.ARMS, z, strict=True))
        for bg, (lo, hi) in p.PAIRS.items():
            res = section["backgrounds"][bg]
            for m, c in (("near", 1), ("far", 2)):
                total += checks(tab, lo, hi, bg, res["metrics"][m], c)
            a, b = tab[lo], tab[hi]
            for k, report in res["cuts"].items():
                lost = verify_choice(a, b, tab[k + "." + lo], tab[k + "." + hi], report)
                assert lost == res["damage"][k]["lostMax"]
            for name, goal in (("natural", b), ("history", tab[bg + ".63"])):
                for m, report in res["routes"][name].items():
                    verify_choice(a, goal, a, tab[bg + "." + m], report)
    assert total == doc["tests"] == 344
