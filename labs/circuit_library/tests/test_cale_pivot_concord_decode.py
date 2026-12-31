"""Disentangle pure question/layout effects from letter identity evidence."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_decode as dec


def test_single_factor_effects_cancel_when_forming_the_interaction():
    axes = np.eye(26)
    ids = np.array([[0, 3, 1, 2]] * 96)
    terms = [axes[0] - axes[3], axes[2] - axes[4], axes[7]]
    rng = np.random.default_rng(679)
    x = np.empty((2, 2, 96, 26))
    base = rng.normal(size=(96, 26))
    for i, z in enumerate((1, -1)):
        for j, q in enumerate((1, -1)):
            x[i, j] = base + z * terms[0] + q * terms[1] + z * q * terms[2]
    for expected, obs in zip(terms, dec.decompose(x), strict=True):
        assert np.allclose(expected, obs)
    x = np.rint(x - base)
    r = dec.decode(x, ids)
    assert np.all(r["layout"] == 2) and not np.any(r["direction"])
    assert np.all(r["exact"] == -0.5)
    for i in range(2):
        for j in range(2):
            x[i, j] = (-1) ** (i + j) * terms[0]
    assert np.all(dec.decode(x, ids)["exact"] == 0.5)
    assert np.all(dec.decode(-x, ids)["inverted"] == 1)
    x[:, :, :, 1] = x[:, :, :, 0]
    assert (dec.decode(x, ids)["exact"] == -0.5).all()


def test_worker_order_and_sum_validated():
    g = np.zeros((3, 24, 64, 5, 26))
    for j in range(3):
        for a in range(64):
            n = 3 * (a // 2) + j + 100 * (a % 2)
            g[j, :, a, (0, 2), 0] = n
            g[j, :, a, (0, 2), 1] = -n
    pack = {"plan": dec.lab_plan.digest(dec.d.PLAN), "jobs": g}
    y = dec.grid(pack)
    for z in (0, 1):
        assert np.array_equal(y[5, z, :, 0, 0], np.arange(96) + z * 100)
    g[0, 0, 0, 2, :2] = [1, -1]
    with pytest.raises(ValueError, match="centered"):
        dec.grid(pack)


def test_negative_control_uses_layout_predictor_and_joint_test_needs_both_signs():
    yes = {k: {"positive": {"passed": True}} for k in dec.d.TESTS}
    yes["direction"]["positive"]["passed"] = False
    assert not dec.decisions(yes, 0)["prediction"]
    assert dec.decisions(yes, 1)["prediction"]
    yes["gain"]["positive"]["passed"] = False
    assert not dec.decisions(yes, 1)["prediction"]
    assert dec.rho(np.ones(8), np.arange(8)) is None


@pytest.mark.skipif(
    not (p.ROOT / "pivot-concord-coding.json").exists(), reason="private natural states"
)
def test_features_and_signed_costs_against_the_four_original_questions():
    doc = json.loads((p.ROOT / "pivot-concord-coding.json").read_bytes())
    cap = json.loads((p.ROOT / "pivot-673/natural.json").read_bytes())
    scores = [
        json.loads((p.ROOT / f"pivot-673/trace-{j}.json").read_bytes())["rows"]
        for j in range(3)
    ]
    assert doc["tails"] == 840
    for row in doc["rows"]:
        i, c = row["i"], row["context"]
        for k, (name, e) in enumerate(zip(dec.d.KEYS, dec.EDITS, strict=True)):
            gains = []
            crosses = []
            layouts = []
            queries = []
            foils = []
            exact = 0
            for n, (word, other) in enumerate(p.words(i)):
                j = n % 3
                raw = np.zeros((4, 26))
                cost = 0
                for z in (0, 1):
                    for q in (0, 1):
                        idx = 2 * (n // 3) + z
                        raw[2 * z + q] = cap["jobs"][j][i + q][idx][k]
                        r = scores[j][i + q]["live"]
                        a, b = r["native"][idx], r[p.arm(e, 0, "none", "none")][idx]
                        cost += ((a[0] - b[0]) - (a[1] - b[1])) / 4
                gains.append(cost)
                x, y, f, g = [
                    ord(u) - 65 for u in (word[0], other[0], word[1], word[4])
                ]
                diff = (raw[0] - raw[1] + raw[3] - raw[2]) / 4
                crosses.append(diff[x] - diff[y])
                foils.append(diff[x] - diff[y] - diff[f] + diff[g])
                exact += int(
                    diff[x] > np.delete(diff, x).max()
                    and diff[y] < np.delete(diff, y).min()
                )
                pair = raw[:, x] - raw[:, y]
                layouts.append(pair @ [1, 1, -1, -1] / 4)
                queries.append(pair @ [1, -1, 1, -1] / 4)
            pred = layouts if c == 1 else crosses
            obs = row["entries"][name]
            expected = {
                "direction": crosses,
                "layout": layouts,
                "question": queries,
                "aboveFoil": foils,
                "gain": gains,
                "sameSign": (np.multiply(gains, pred) > 0) - 0.5,
                "exact": exact / 96 - 0.5,
            }
            for key, v in expected.items():
                assert obs["stats"][key] == pytest.approx(
                    np.mean(v), rel=1e-9, abs=1e-9
                )
            for k2, b in (("corr", gains), ("rotation", np.roll(gains, 24))):
                if np.std(b) and np.std(pred):
                    assert obs[k2] == pytest.approx(
                        np.corrcoef(pred, b)[0, 1], abs=1e-8
                    )
