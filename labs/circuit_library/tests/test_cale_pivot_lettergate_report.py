"""Independent choice counts and exact sign tests for every recorded layer-38 cut."""

import json
from itertools import permutations
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_lettergate_report as g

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


def audit(z, doc):
    x = z[1:65]
    err = (x - x[-1]) ** 2
    den = err[0]
    n = 0
    if den.sum():
        y = 1 - err.sum(1) / den.sum()
        delta = np.zeros(6)
        for order in permutations(range(6)):
            mask = 0
            for j in order:
                nxt = mask + 2**j
                delta[j] += y[nxt] - y[mask]
                mask = nxt
        np.testing.assert_allclose(delta / 720, doc["phi"], atol=1e-10)
        np.testing.assert_allclose(
            y, [doc["scores"][str(k)]["value"] for k in range(64)], atol=1e-10
        )
    else:
        assert doc["phi"] is None
    for k in range(1, 63):
        t = doc["tests"][str(k)]
        a, b = err[k], err[63 - k]
        for key, v in (
            ("over", den - 2 * a),
            ("under", 2 * b - den),
            ("better", b - a),
        ):
            verify(t[key], v, 65536)
            n += 1
    after = (z[66::2] - z[65::2]) ** 2
    for j, q in enumerate(after):
        t = doc["tests"][f"d{j}"]
        verify(t["over"], den - 2 * q, 65536)
        n += 1
        if den.sum():
            assert doc["scores"][f"d{j}"]["value"] == pytest.approx(
                1 - q.sum() / den.sum(), abs=1e-8
            )
        for i, w in enumerate(after):
            if i != j:
                verify(t[str(i)], w - q, 65536)
                n += 1
    return n


def test_constant_target_and_conditional_first_group():
    z = np.zeros((73, 192))
    draws = np.ones((5, 192))
    d = g.metric(z, draws)
    assert d["passed"] == d["drops"] == []
    z[2:65:2] = 1
    z[68::2] = 1
    d = g.metric(z, draws)
    assert d["drops"] == [0] and d["passed"] == list(range(1, 63, 2))
    assert audit(z, d) == 202


def test_scores_choices_and_projection_loss():
    path = p.ROOT / "pivot-lettergate.json"
    if not path.exists():
        pytest.skip("regenerate 766 scores first")
    doc = json.loads(path.read_bytes())
    y = np.full((10, 73, 192, 14), np.nan)
    for j in range(3):
        for i, r in enumerate(
            json.loads((p.ROOT / f"pivot-766/chain-{j}.json").read_bytes())["rows"]
        ):
            y[i, :, j::3] = r["scores"]
    assert np.isfinite(y).all() and np.array_equal(y[:, 0], y[:, 1])
    wins = y[..., 0] > y[..., 6]
    selected = np.where(y[..., 5] > y[..., 6], y[..., 3], -1)
    miss = wins[:, 0:1] & ~wins & (selected == 32)
    first, second = [miss[i : i + 3, 64].any(0).astype(int) for i in (0, 5)]
    verify(doc["replication"]["test"], first - second, 8)
    n = 0
    for i, r in enumerate(doc["rows"]):
        for j, k in enumerate(p.ARMS):
            a = r["choices"][k]
            assert a["won"] == wins[i, j].sum()
            assert a["lost"] == (wins[i, 0] & ~wins[i, j]).sum()
            assert a["lostA"] == miss[i, j].sum()
            assert a["addedA"] == (miss[i, j] & ~miss[i, 64]).sum()
            assert a["matchedA"] == (miss[i, j] & miss[i, 64]).sum()
            assert a["ties"] == (selected[i, j] < 0).sum()
        for j, t in enumerate(r["lesions"]):
            x = 65 + 2 * j
            assert (
                t["contrast"]["lostA"]
                == (wins[i, x] & ~wins[i, x + 1] & (selected[i, x + 1] == 32)).sum()
            )
            assert t["intact"] == bool(
                t["accuracy"]["pass"] and (wins[i, 0] & ~wins[i, x]).sum() <= 1
            )
        for k, d in r["metrics"].items():
            ids = (10, 11, 12) if k == "A-ref" else (0,)
            n += audit(sum(y[i, ..., 9] - y[i, ..., c] for c in ids), d)
    assert n == doc["tests"] == 3636
