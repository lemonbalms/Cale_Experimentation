"""Rebuild every preregistered test and unique-winner count from the raw scores."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_initials as p


def audit(z, r):
    z = z.reshape(192, -1).sum(1)
    pos, neg = int((z > 0).sum()), int((z < 0).sum())
    m = pos + neg
    prob = sum(comb(m, k) for k in range(neg + 1)) / (1 << m)
    a, b = z[:96].mean(), z[96:].mean()
    assert (pos, neg) == (r["positive"], r["negative"])
    assert prob == pytest.approx(r["p"], abs=0, rel=1e-9)
    np.testing.assert_allclose(r["means"], [a, b], rtol=1e-9, atol=1e-12)
    assert r["pass"] == bool(a > 0 and b > 0 and prob < 0.025 / 4096)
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
        jobs = json.loads((root / f"pivot-738/chain-{j}.json").read_bytes())
        for r, (c, i, u) in zip(jobs["rows"], p.ROWS, strict=True):
            block, k, w, q = p.Panel(c).indices(i)
            a = y[4 * c + 2 * w + q, u]
            a[:, 96 * block + j : 96 * (block + 1) : 3, k // 2] = np.array(
                r["scores"]
            ).reshape(len(p.ARMS), 32, 2, 13)
    assert np.isfinite(y).all()
    return y


def audit_all(doc, y):
    tested = 0
    for cell, group in zip(doc["cells"], y, strict=True):
        n = group[:, 0]
        diff = n[0] - n[1]
        u, c, a, d = [diff[..., k] for k in range(9, 13)]
        for name, z in [
            ("U-C", u - c),
            ("U-ref", u - (a + d) / 2),
            ("ref-C", (a + d) / 2 - c),
        ]:
            row = cell["baseline"][name]
            assert row["change"]["value"] == pytest.approx(z.mean())
            tested += audit(z, row["positive"]) + audit(-z, row["negative"])
        for s in range(2):
            t = cell["paths"][s]
            high = n[1 - s]
            target = high[..., 9] - high[..., 10]
            home = n[s, ..., 9] - n[s, ..., 10]
            den = np.square(home - target)
            errors = {}
            for k, row in t["values"].items():
                x = (
                    high
                    if k == "donor"
                    else group[
                        1 - s if k.startswith("~") else s,
                        p.ARMS.index(k.removeprefix("~")),
                    ]
                )
                recount(n[s], high, x, cell["choices"]["sides"][s][k])
                e = np.square(x[..., 9] - x[..., 10] - target)
                errors[k] = e
                assert row["value"] == pytest.approx(1 - e.sum() / den.sum(), abs=1e-9)
            for k, r in t["tests"].items():
                if k == "specific":
                    for ctrl in ("early", "markers"):
                        tested += audit(errors[ctrl] - errors["late"], r[ctrl])
                else:
                    a = errors[k]
                    b = errors[k[1:] if k.startswith("~") else "~" + k]
                    tested += (
                        audit(den - 2 * a, r["over"])
                        + audit(2 * b - den, r["under"])
                        + audit(b - a, r["greater"])
                    )
            late = group[s, p.ARMS.index("late")]
            target = late[..., 9] - late[..., 10]
            z = cell["projection"]["reuse"][s]
            for sl, block in zip(
                (slice(None, 96), slice(96, None), slice(None)),
                z["blocks"],
                strict=True,
            ):
                for arm in ("axis", "mean", "rest", "rotation"):
                    x = group[s, p.ARMS.index(arm)]
                    r = 1 - (
                        np.square(target - x[..., 9] + x[..., 10])[sl].sum()
                        / np.square(target - home)[sl].sum()
                    )
                    assert block["values"][arm] == pytest.approx(r, abs=1e-9)
    assert tested == doc["results"]["tests"] == 1808


def test_raw_evidence():
    file = p.ROOT / "pivot-initials.json"
    if not file.exists():
        pytest.skip("private evidence")
    audit_all(json.loads(file.read_bytes()), read(p.ROOT))
