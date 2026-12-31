"""Independently recount A losses, all exact contrasts and path recovery."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_alphashift_report as g

p = g.p


def verify(t, x, family):
    n = int(np.count_nonzero(x))
    k = int(np.count_nonzero(x > 0))
    prob = sum(comb(n, j) for j in range(n - k + 1)) / 2**n
    assert (t["positive"], t["negative"]) == (k, n - k)
    assert t["p"] == pytest.approx(prob, rel=1e-9, abs=0)
    m = [x[:96].mean(), x[96:].mean()]
    np.testing.assert_allclose(t["means"], m, atol=1e-10)
    assert t["pass"] == bool(min(m) > 0 and prob < 0.025 / family)


def test_no_motion_and_duplicate_stem():
    m = g.metric(np.ones((20, 192)), np.ones((1, 192)))
    assert not any(m["flags"].values())
    a = np.zeros((10, 20, 192), bool)
    a[:3, 1, 12] = True
    a[1, 1, 121] = True
    got = g.answers(a, [{"accuracy": {"pass": True}}] * 10)
    assert got["sets"]["ko"]["mean"] == [1, 1]
    assert got["tests"]["mean.en"]["p"] == 0.25 and not got["pass"]["mean"]


def test_raw_signs_and_choices():
    path = p.ROOT / "pivot-alphashift.json"
    if not path.exists():
        pytest.skip("regenerate 757 shards first")
    d = json.loads(path.read_bytes())
    y = np.full((10, 20, 192, 14), np.nan)
    for j in range(3):
        for q, row in enumerate(
            json.loads((p.ROOT / f"pivot-757/chain-{j}.json").read_bytes())["rows"]
        ):
            y[q, :, j::3] = row["scores"]
    assert np.isfinite(y).all()
    win = y[..., 0] > y[..., 6]
    lost = win[:, 0:1] & ~win
    first = np.where(y[..., 5] > y[..., 6], y[..., 3], -1)
    bad = lost & (first == 32)
    for k, t in d["answers"]["tests"].items():
        left, right = k.split(".")
        j = 5 if right == "en" else 0
        a = bad[:3, p.ARMS.index(left)].any(0).astype(int)
        b = bad[j : j + 3, 1 if j else p.ARMS.index(right)].any(0)
        verify(t, a - b, 32)
    n = 0
    for i, row in enumerate(d["rows"]):
        for j, k in enumerate(p.ARMS):
            t = row["choices"][k]
            assert t["won"] == win[i, j].sum()
            assert t["lost"] == lost[i, j].sum() and t["lostA"] == bad[i, j].sum()
            assert t["matched60"] == (bad[i, j] & bad[i, 3]).sum()
        for gap, z in row["metrics"].items():
            v = y[i]
            x = dict(
                zip(
                    p.ARMS,
                    sum(
                        v[..., 9] - v[..., j]
                        for j in ((10, 11, 12) if gap == "A-ref" else (0,))
                    ),
                    strict=True,
                )
            )
            for arm in ("mean", "only60"):
                for k, test in z[arm].items():
                    verify(test, x[arm] - x[k], 4096)
                    n += 1
            for mode, q in (("position", "mean"), ("routes", "only60")):
                err = {k: (w - x[q]) ** 2 for k, w in x.items()}
                d0 = err["native"]
                for k, loss in err.items():
                    out = z[mode]["scores"][k]["value"]
                    if d0.sum():
                        assert out == pytest.approx(1 - loss.sum() / d0.sum(), abs=1e-8)
                    else:
                        assert out is None
                for k, t in z[mode]["tests"].items():
                    c = (
                        "only59"
                        if mode == "position"
                        else ("prefix" if k.startswith("last") else "last") + k[-2:]
                    )
                    verify(t["over"], d0 - 2 * err[k], 4096)
                    verify(t["under"], 2 * err[c] - d0, 4096)
                    verify(t["lead"], err[c] - err[k], 4096)
                    n += 3
    assert n == d["tests"] == 756
