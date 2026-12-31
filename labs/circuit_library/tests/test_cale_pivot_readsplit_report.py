"""Independent checks on scores, margins, decisions and exact paired contrasts."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_readsplit_report as g

p = g.p


def check_test(doc, x, family=65536):
    n = int((x != 0).sum())
    k = int((x > 0).sum())
    prob = sum(comb(n, j) for j in range(n - k + 1)) / 2**n
    assert doc["p"] == pytest.approx(prob, abs=0, rel=1e-9)
    assert (doc["positive"], doc["negative"]) == (k, n - k)
    means = x.reshape(2, 96).mean(1)
    np.testing.assert_allclose(doc["means"], means, atol=1e-10)
    assert doc["pass"] == bool(min(means) > 0 and prob < 0.025 / family)


def check_scores(z, d):
    err = (z - z[64]) ** 2
    den = err[0]
    signals = {}
    for m in range(1, 63):
        a, b = err[1 + m], err[64 - m]
        signals[str(m)] = {"over": den - 2 * a, "under": 2 * b - den, "better": b - a}
        assert d["scores"][str(m)]["value"] == pytest.approx(
            1 - a.sum() / den.sum(), abs=1e-9
        )
    power = (z[66:89:2] - z[65:89:2]) ** 2
    for j, x in enumerate(power):
        scope = ("d", "last", "prefix")[j // 4]
        k = scope + str(j % 4)
        signals[k] = {"over": den - 2 * x}
        if j >= 4:
            signals[k]["scope"] = power[j + 4 if j < 8 else j - 4] - x
        for l in range(4):
            if j % 4 != l:
                signals[k][("vs" if j >= 4 else "") + str(l)] = (
                    power[j // 4 * 4 + l] - x
                )
        scores = d["scores"] if j < 4 else d["extended"]
        assert scores[k]["value"] == pytest.approx(1 - x.sum() / den.sum(), abs=1e-9)
    for j in range(32):
        a, b = err[89 + j], err[121 + j]
        k = f"add{j}"
        for arm, v in ((k, a), (f"omit{j}", b)):
            assert d["extended"][arm]["value"] == pytest.approx(
                1 - v.sum() / den.sum(), abs=1e-9
            )
        signals[k] = {
            "over": den - 2 * a,
            "under": 2 * b - den,
            "lead": b - a,
            "over48": err[49] - a,
        }
        signals[k].update({f"vs{l}": err[89 + l] - a for l in range(32) if l != j})
    actual = {**d["tests"], **d["matches"]}
    assert actual.keys() == signals.keys()
    for arm, t in signals.items():
        assert set(t) == set(actual[arm])
        for k, value in t.items():
            check_test(actual[arm][k], value)
    return sum(map(len, signals.values()))


def test_zero_effect_has_no_leaders():
    d = {}
    g.extended(np.zeros((153, 192)), np.ones((3, 192)), d)
    assert not d["leaders"] and d["extended"]["last0"]["value"] is None


def test_prediction_excludes_equalities_and_native_misses():
    z = np.zeros((65, 192, 14))
    z[0, :3, 8] = 1
    z[0, :3, 0] = [2, 4, 6]
    z[64, :, 3] = 32
    z[64, :, 5] = 1
    d = g.risks(z, 1)
    assert (d["tp"], d["fn"], d["fp"], d["tn"]) == (1, 2, 0, 0)
    assert d["gapA"] == [[2, 2, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]]


def test_prior_shift_and_frozen_prediction():
    if not (p.ROOT / "pivot-766/chain-0.json").exists():
        pytest.skip("requires the reference data")
    old = np.zeros(10)
    for j in range(3):
        for i, t in enumerate(
            json.loads((p.ROOT / f"pivot-766/chain-{j}.json").read_bytes())["rows"]
        ):
            z = np.array(t["scores"])
            old[i] += ((z[64, :, 9] - z[64, :, 0]) - (z[0, :, 9] - z[0, :, 0])).sum()
    np.testing.assert_array_equal(old, g.frozen)


def test_all_comparisons():
    path = p.ROOT / "pivot-readsplit.json"
    if not path.exists():
        pytest.skip("requires output")
    doc = json.loads(path.read_bytes())
    y = np.full((10, 153, 192, 14), np.nan)
    for j in range(3):
        raw = json.loads((p.ROOT / f"pivot-776/chain-{j}.json").read_bytes())
        for i, t in enumerate(raw["rows"]):
            y[i, :, j::3] = t["scores"]
    assert np.isfinite(y).all() and np.array_equal(y[:, 0], y[:, 1])
    wins = y[..., 0] > y[..., 6]
    selected = np.where(y[..., 5] > y[..., 6], y[..., 3], -1)
    miss = wins[:, 0:1] & ~wins & (selected == 32)
    ko, en = [miss[i : i + 3, 64].any(0).astype(int) for i in (0, 5)]
    check_test(doc["test"], ko - en, 8)
    n = 0
    for i, r in enumerate(doc["rows"]):
        for j, k in enumerate(p.ARMS):
            x = r["choices"][k]
            assert x["lostA"] == miss[i, j].sum()
            assert x["matchedA"] == (miss[i, j] & miss[i, 64]).sum()
            assert x["addedA"] == (miss[i, j] & ~miss[i, 64]).sum()
            assert x["won"] == wins[i, j].sum()
            assert x["ties"] == (selected[i, j] < 0).sum()
        for j, k in enumerate(p.SPLIT[::2]):
            t = r["sites"][k[:-2]]
            a = 73 + 2 * j
            assert (
                t["contrast"]["lostA"]
                == (wins[i, a] & ~wins[i, a + 1] & (selected[i, a + 1] == 32)).sum()
            )
            assert t["intact"] == bool(
                t["accuracy"]["pass"] and (wins[i, 0] & ~wins[i, a]).sum() <= 1
            )
        if "risks" in r:
            risk = r["risks"]
            margin = y[i, 0, :, 0] - y[i, 0, :, 9]
            est = wins[i, 0] & (margin < g.frozen[i] / 192)
            assert risk["tp"] == (miss[i, 64] & est).sum()
            assert risk["fp"] == (est & ~miss[i, 64]).sum()
            assert risk["fn"] == (miss[i, 64] & ~est).sum()
            for name, gap in (
                ("gapA", margin),
                ("margin", y[i, 0, :, 0] - y[i, 0, :, 6]),
            ):
                for ix, mask in enumerate([wins[i, 0], miss[i, 64], est]):
                    np.testing.assert_array_equal(
                        np.bincount(
                            np.digitize(gap[mask], [4, 6], right=True), minlength=3
                        ),
                        np.array(risk[name])[:, ix],
                    )
        for k, d in r["metrics"].items():
            ids = (10, 11, 12) if k == "A-ref" else (0,)
            n += check_scores(sum(y[i, ..., 9] - y[i, ..., j] for j in ids), d)
    assert doc["tests"] == n == 24516
