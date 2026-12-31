"""Independently test additive logit predictions, threshold failures and signs."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import pivot_crossroads_sum as f

p = f.p
verify_sign = runpy.run_path(
    str(Path(__file__).with_name("test_cale_pivot_neighbor_audit.py"))
)["verify_sign"]


def test_nonadditive_and_additive_recovery_are_distinct():
    # Only additive recovery, nonadditive recovery, and an additive tie.
    a = np.array([[3, -3], [3, -3], [3, -3]])
    b = -a
    h = np.array([[1, -1], [2, -2], [1, -1]])
    v = np.array([[1, -1], [2, -2], [2, -2]])
    result = f.classify(np.stack([a, b, h, v]))
    assert result["neither"] == 3 and result["addWhenNeither"] == 1
    assert result["needsInteraction"] == 2 and result["wrong"] == result["tie"] == 2
    assert f.classify(np.zeros((4, 0, 2)))["pairs"] == 0
    with pytest.raises(ValueError, match="strict"):
        f.classify(np.stack([a, a, h, v]))


def test_power_threshold_is_not_evidence_for_either_side_when_mixed():
    h = np.ones((192, 2))
    out = f.interaction([0 * h, 2 * h, h, h])
    assert out["smallAndBetter"] and not out["large"]
    assert out["relativeError"] == {"heads": 0.25, "rest": 0.25, "sum": 0}
    out = f.interaction([0 * h, 2 * h, h, 0 * h])
    assert not out["smallAndBetter"] and out["large"]
    a = h.copy()
    a[96:] = 0
    out = f.interaction([0 * h, 2 * h, h, a])
    assert not out["smallAndBetter"] and not out["large"]


def test_interaction_uses_the_actual_wrong_winner():
    # A strict exchange between target and a third token.
    y = np.zeros((4, 192, 2, 2, 2, 2, 11))
    y[..., 8] = 1
    sub = y[:, 0, 0, 0, 0]
    sub[:, :, 5] = 1
    sub[:2, :, 0] = [[1, 0], [0, 1]]
    sub[:2, :, 7] = [[0, 1], [1, 0]]
    sub[:2, :, 3] = [[32, 50], [50, 32]]
    sub[:2, :, 10] = [[0, 1], [1, 0]]
    part = type("Cohort", (), {"words": lambda _, i: [["ABCDEF"]]})()
    out = f.strict_cases(y, part, True)
    assert out["near"]["pairs"] == 0 and out["any"]["pairs"] == 1
    assert out["any"]["add"] == 1
    sub[1, 0, 10] = 0
    with pytest.raises(ValueError, match="same wrong winner"):
        f.strict_cases(y, part, True)


def test_fresh_factorial_contrasts_on_raw_scores():
    path = p.ROOT / "pivot-crossroads-factor.json"
    if not path.exists():
        pytest.skip("private scores absent")
    doc = json.loads(path.read_bytes())
    assert doc["plan"] == p.lab_plan.digest(f.design.PLAN)
    raw = [
        json.loads((p.ROOT / f"pivot-713/chain-{j}.json").read_bytes())
        for j in range(3)
    ]
    for origin in p.SITES:
        indices = [
            p.ARMS.index(k)
            for k in ("native", origin + ".source", origin + ".all", origin + ".allOff")
        ]
        for c, row in enumerate(doc[origin]["rows"]):
            for metric, col in [("near", 1), ("far", 2)]:
                groups = np.zeros((4, 192))
                for j, job in enumerate(raw):
                    for t, rec in enumerate(job["rows"][c * 16 : c * 16 + 16]):
                        a = np.asarray([rec["scores"][i] for i in indices])
                        n, l, h, v = a[..., 0] - a[..., col]
                        part = np.stack(
                            [
                                (l - n) ** 2,
                                (h - l) ** 2,
                                (v - l) ** 2,
                                ((l - h) - (v - n)) ** 2,
                            ]
                        )
                        start = j + 96 * (t // 8)
                        groups[:, start : start + 96 : 3] += part.reshape(4, 32, 2).sum(
                            2
                        )
                d, h, v, e = groups
                g = row[metric]
                for k, x in zip(("heads", "rest", "sum"), (h, v, e), strict=True):
                    assert np.isclose(g["relativeError"][k], x.sum() / d.sum())
                for k, x in (
                    ("beatsHeads", h - e),
                    ("beatsRest", v - e),
                    ("small", d - 10 * e),
                    ("large", 10 * e - d),
                ):
                    verify_sign(x, g["tests"][k])
