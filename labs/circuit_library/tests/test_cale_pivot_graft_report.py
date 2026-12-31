"""Known additive and interaction effects, invalid donors and ties."""

from itertools import permutations

import numpy as np
import pytest

from experiments.cale import pivot_graft_report as r
from experiments.cale import pivot_graft_verify as verify

p = r.p


def test_all_orderings_reconstruct_and_signed_offset_has_the_right_direction():
    gen = np.random.default_rng(692)
    x = gen.integers(-24, 25, (16, 96)).astype(float) / 8
    result = np.array(r.shapley(dict(zip(p.MASKS, x, strict=True)))) / 12
    brute = np.zeros_like(result)
    for perm in permutations(range(4)):
        previous = 0
        for k in perm:
            after = previous | (1 << k)
            brute[k] += x[previous] - x[after]
            previous = after
    assert np.array_equal(result, brute / 24)
    f = {k: np.ones(3) * 6 for k in p.NAMES}
    for m, k in enumerate(p.MASKS):
        f[k] = f[k] + int(bool(m & 1)) * 3 - int(bool(m & 8)) * 4
    d = r.contrasts(f, f)
    assert tuple(d) == p.TESTS
    assert all(
        (d[k] == value).all()
        for k, value in {
            "onlyD": 4,
            "full": 1,
            "phiD": 4,
            "phiM": -3,
            "offset": 3,
            "halfOffset": 1,
            "nonlinear": 0,
        }.items()
    )


def test_specificity_requires_both_axes_and_rejects_a_large_reversed_control():
    f = {k: np.zeros(96) for k in p.NAMES}
    g = {k: np.zeros(96) for k in p.AUX}
    f["size_sameP"][:] = 4
    g["size_novelP"][:] = 4
    f["size_orderN"][1] = 6
    g["size_sameN"][2] = 5
    d = r.contrasts(f, g)
    assert d["beyondAll"][:3].tolist() == [2, -1, 2]
    assert d["novelBeyond"][:3].tolist() == [2, 2, -0.5]
    assert d["specificity"][:3].tolist() == [2, 2, -0.5]
    good = {k: {"valid": True} for k in p.MATCH}
    assert all(r.admissible(k, True, True, good) for k in p.TESTS)
    assert not r.admissible("sameAdd", True, False, good)
    assert r.admissible("onlyD", True, False, good)
    good["size_novelN"]["valid"] = False
    assert not r.admissible("specificity", True, True, good)
    assert r.admissible("sameAdd", True, True, good)
    assert not r.admissible("novelMatched", True, True, good)


def test_stratifies_by_original_runner_even_if_the_other_endpoint_is_far_behind():
    a = np.array(
        [[3, 2, 4, 6, 3, 2], [3, 1, 4, 5, 3, 1.5], [3, 3, 4, 5, 3, 3]], dtype=float
    )
    y = {k: a.copy() for k in p.NAMES}
    y["flip"][0] = [2, 3, 6, 4, 3, 2]
    y["flip"][1] = [2, 1, 4, 5, 2, 2]
    y["sameP"][0] = y["flip"][0]
    out = r.strata(y, np.array([6, 6, 5]))
    assert out["nearRival"]["flip"]["runnerWon"] == 1
    assert out["nearRival"]["flip"]["back"] == 0
    assert out["farOther"]["flip"]["back"] == out["farOther"]["flip"]["targetTied"] == 1
    assert sum(x["flip"]["eligibleWins"] for x in out.values()) == 2


def test_auxiliary_scores_must_be_compatible_with_top_two(monkeypatch):
    monkeypatch.setattr(p, "words", lambda i: [("PEJKLV", "VEJKLP")] * 96)
    data = {
        stage: {k: [[5.0, 4.0, 47.0, 50.0, 5.0, 4.0]] * 64 for k in p.AUX}
        for stage in p.READS
    }
    data["novel"] = {
        stage: {k: [[5.0, 3.0], [3.0, 5.0]] * 32 for k in p.AUX} for stage in p.READS
    }
    verify.novel(data, 0, 0)
    data["novel"]["live"]["cut"][0] = [5, 6]
    with pytest.raises(ValueError, match="novel rank"):
        verify.novel(data, 0, 0)
