"""Independent checks of behavioral contrasts and weight controls."""

import numpy as np
import pytest

from experiments.cale import pivot_tap_report as f
from experiments.cale import preflight
from tests.test_cale_pivot_state_report import rebuild


def test_filter_claim_requires_matched_controls_and_loss_of_difference():
    gates = {l: {"pass": True} for l in "AB"}
    checks = {l: [{"pass": True, "source": True} for _ in range(2)] for l in gates}
    x = {
        l: {
            tag: {
                k: np.zeros((96, 2)) for k in ("native", "gap", "other", "target_gap")
            }
            for tag in f.p.ARMS
        }
        for l in gates
    }
    tests = {k: {"pass": True} for k in f.terms(x)}
    assert len(tests) == 184 and all(f.verdict(gates, tests, checks).values())
    tests["A.difference.matched.1.margin"]["pass"] = False
    tests["B.pair.lag2.0.wins"]["pass"] = False
    checks["A"][0]["source"] = False
    d = f.verdict(gates, tests, checks)
    assert d["A.pair.1"] and not d["A.signal.1"] and not d["B.signal.0"]
    assert d["A.clean.0"] and not d["A.pair.0"] and d["B.signal.1"]


def test_frozen_tap_recount():
    study = f.p.Study()
    result = preflight.read(study.ROOT / "pivot-tap.json")
    assert f.main() == result
    shards = [preflight.read(study.ROOT / f"pivot-310/tap-{j}.json") for j in range(3)]
    weights = shards[0]["audit"][0]["weights"]
    assert f.filters(weights) == result["weights"]["pass"]
    weights[1][1]["rotate"]["size"] *= 2
    assert not f.filters(weights)
    weights[1][1]["restore"] = "bad"
    with pytest.raises(ValueError, match="kernel identities"):
        f.filters(weights)
    for g, group in enumerate(study.GROUPS):
        block = result["cohorts"][group]
        for prompt, l in enumerate("AB"):
            for t in [0, 1]:
                gap, _ = rebuild(study, shards, g, prompt, t)
                for arm, tag in enumerate(study.ARMS):
                    score = block["scores"][l][tag]
                    for b, (target, metric) in enumerate(
                        (("native", "gap"), ("other", "target_gap"))
                    ):
                        assert (gap[b, arm] > 0).sum() == score[target][t]
                        assert abs(gap[b, arm].mean() - score[metric][t]) < 1e-8
                for m, c in (("wins", (gap > 0).astype(int)), ("margin", gap)):
                    # Each variant has 3 consecutive rows. The difference is paired before taking the worst control.
                    ids = [0, 8, 9] + [j for j in range(32) if j not in f.p.REF]
                    table = c[:, ids].reshape(2, 9, 3, 96)
                    values = (
                        table[0, :, 0],
                        table[1, :, 1],
                        table[1, :, 2],
                        table[1, :, 2] - table[1, :, 1],
                    )
                    for name, v in zip(f.CHANNELS, values, strict=True):
                        np.testing.assert_array_equal(v[0], v[8])
                        for suffix, reference in zip(
                            ("", ".lag0", ".lag2", ".lag3", ".matched"),
                            (v[0], v[1], v[3], v[4], v[5:8].min(0)),
                            strict=True,
                        ):
                            test = block["tests"][f"{l}.{name}{suffix}.{t}.{m}"]
                            delta = reference - v[2]
                            assert abs(test["mean"] - delta.mean()) < 1e-8
                            np.testing.assert_allclose(
                                test["panels"], delta.reshape(4, 24).mean(1), atol=1e-8
                            )
