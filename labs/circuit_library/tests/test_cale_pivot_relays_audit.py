"""Rebuild every preregistered test and unique-winner count from the raw scores."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_relays as p


def audit(z, r):
    z = z.reshape(192, -1).sum(1)
    pos, neg = int((z > 0).sum()), int((z < 0).sum())
    m = pos + neg
    prob = sum(comb(m, k) for k in range(neg + 1)) / (1 << m)
    a, b = z[:96].mean(), z[96:].mean()
    assert (pos, neg) == (r["positive"], r["negative"])
    assert prob == pytest.approx(r["p"], abs=0, rel=1e-9)
    np.testing.assert_allclose(r["means"], [a, b], rtol=1e-9, atol=1e-12)
    assert r["pass"] == bool(a > 0 and b > 0 and prob < 0.025 / 16384)
    return 1


def recount(n, d, t, r):
    # Alternate ranking from the score lead, independent of stored target-rank counts.
    def stats(a):
        w = a[..., 0] > a[..., 6]
        return w, np.where(a[..., 5] == a[..., 6], -1, a[..., 3])

    home, a = stats(n)
    _, b = stats(d)
    hits, z = stats(t)
    changed = (a >= 0) & (b >= 0) & (a != b)
    moved = (a >= 0) & (z >= 0) & (a != z)
    assert hits.sum() == r["won"]
    assert (home & ~hits).sum() == r["lost"] and (~home & hits).sum() == r["gained"]
    assert (z < 0).sum() == r["ties"] and ((z == b) & (z >= 0)).sum() == r["same"]
    assert (changed & (z == b)).sum() == r["matched"] and changed.sum() == r[
        "goalChanges"
    ]
    assert (~changed & moved).sum() == r["new"] and (
        changed & moved & (z != b)
    ).sum() == r["other"]
    for k, q in zip("UCAD", (52, 34, 32, 35), strict=True):
        at = z == q
        assert r[k] == [
            at.sum(),
            (at & (a == q)).sum(),
            (at & (a != q)).sum(),
            (at & (b == q)).sum(),
            (at.reshape(192, -1).any(1)).sum(),
        ]


def read(root):
    y = np.full((8, 2, len(p.ARMS), 192, 2, 2, 13), np.nan)
    for j in range(3):
        jobs = json.loads((root / f"pivot-745/chain-{j}.json").read_bytes())
        for r, (c, i, u) in zip(jobs["rows"][4:], p.ROWS, strict=True):
            block, k, w, q = p.Panel(c).indices(i)
            a = y[4 * c + 2 * w + q, u]
            a[:, 96 * block + j : 96 * (block + 1) : 3, k // 2] = np.array(
                r["scores"]
            ).reshape(len(p.ARMS), 32, 2, 13)
    assert np.isfinite(y).all()
    return y


def audit_all(doc, y):
    n = 0
    for cell, group in zip(doc["cells"], y, strict=True):
        for s, side in enumerate(cell["sides"]):
            tab = dict(zip(p.ARMS, group[s], strict=True))
            tab.update(
                {"~" + k: group[1 - s, i] for i, k in enumerate(p.ARMS[1:16], 1)}
            )
            tab["donor"] = group[1 - s, 0]
            for k, z in tab.items():
                r = side["choices"][k]
                recount(tab["native"], tab["donor"], z, r)
                old = (tab["native"][..., 3] == 52) & (
                    tab["native"][..., 5] > tab["native"][..., 6]
                )
                assert r["oldCorrect"] == (old & (z[..., 0] > z[..., 6])).sum()
                assert r["oldTie"] == (old & (z[..., 5] == z[..., 6])).sum()
            for name, (i, j) in (
                ("U-C", (9, 10)),
                ("gold-U", (0, 9)),
                ("gold-near", (0, 1)),
            ):
                a = {k: t[..., i] - t[..., j] for k, t in tab.items()}
                for target, goal in (
                    ("word", "donor"),
                    ("joint", "m3"),
                    ("tail", "m15"),
                ):
                    m = side["metrics"][name][target]
                    loss = {k: (b - a[goal]) ** 2 for k, b in a.items()}
                    zero = loss["native"]
                    assert m["sse"] == pytest.approx(zero.sum())
                    checks = {
                        "jointOver": zero - 2 * loss["m3"],
                        "jointUnder": 2 * loss["m3"] - zero,
                        "withoutUnder": 2 * loss["~m3"] - zero,
                        "lines": loss["m4"] - loss["m3"],
                        "post": loss["m8"] - loss["m3"],
                    }
                    for one, other, rest in (("m1", "m2", "m14"), ("m2", "m1", "m13")):
                        checks[one + "Over"] = zero - 2 * loss[one]
                        checks[one + "Greater"] = loss[other] - loss[one]
                        checks[one + "Missing"] = (
                            2 * loss[other if target == "joint" else rest] - zero
                        )
                    for x in ("same.", "far."):
                        checks[x + "over"] = zero - 2 * loss[x + "mean"]
                        for k in ("negative", "rotation", "swap", "rest"):
                            checks[x + k] = loss[x + k] - loss[x + "mean"]
                        checks[x + "axis"] = zero - 2 * loss[x + "axis"]
                        checks[x + "control"] = loss[x + "rotation"] - loss[x + "axis"]
                        checks[x + "remainder"] = 2 * loss[x + "rest"] - zero
                    assert checks.keys() == m["tests"].keys()
                    for k, vec in checks.items():
                        n += audit(vec, m["tests"][k])
                    for k, err in loss.items():
                        assert m["values"][k]["value"] == pytest.approx(
                            1 - err.sum() / zero.sum(), abs=1e-12, rel=1e-10
                        )
                    # Independently enumerate all 24 orders rather than using binomial weights.
                    phi = np.zeros(4)
                    for order in permutations(range(4)):
                        current = "native"
                        mask = 0
                        for bit in order:
                            mask |= 1 << bit
                            key = f"m{mask}"
                            phi[bit] += (loss[current] - loss[key]).sum()
                            current = key
                    np.testing.assert_allclose(
                        phi / (24 * zero.sum()), m["phi"], atol=1e-10
                    )
    assert n == doc["tests"] == 3888


def test_all_relay_interventions():
    file = p.ROOT / "pivot-relays.json"
    if not file.exists():
        pytest.skip("requires local raw scores")
    audit_all(json.loads(file.read_bytes()), read(p.ROOT))
