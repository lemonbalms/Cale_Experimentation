"""Checks for full-vocabulary controls, paired signs and causal contrasts."""

import numpy as np
import pytest

from experiments.cale import pivot_thyme_report as r


def test_outside_rival_and_first_word_target_can_be_distinct():
    row = [21, 7, 12, 9, 16, 32, 42, 21, 16, 42, 16, 42, 16, 11, 1]
    s = np.broadcast_to(row, (64, 15)).copy()
    first = np.full(64, 42)
    r.data.validate({"PT": s}, first, "AC")
    z = r.data.measure(np.broadcast_to(row, (96, 15)), np.full(96, 42), 34)
    np.testing.assert_equal(z[0, :8], [0, -5, 1, -9, 12, 21, 16, 5])
    s[0, 11] = 32
    with pytest.raises(Exception, match="outside competitor"):
        r.data.validate({"PT": s}, first, "AC")


def test_controls_blocks_and_geometry_can_each_block_a_claim():
    z = np.zeros((96, 4, 3))
    z[:, :, 0] = 1
    z[:24, 1, 0] = 0
    z[:, 2, 2] = -1
    pos, neg = r.tests(z, [True, True, True, False])
    assert pos["pass"] == [True, False, False, False] and not any(neg["pass"])
    assert pos["p"][0][2] == 2**-96


def test_mediation_is_a_difference_of_matched_pairs():
    row = {k: np.zeros((96, 15)) for k in r.data.inventory(0)}
    align = {k: np.zeros((96, 2, 3)) for k in r.data.KEYS}
    row["early.actual.PT"][:, 3] = 4
    row["cut.actual.PT"][:, 3] = 1
    row["PT"][:, 3] = 2
    align["cut.minus"][:, 1, 0] = 5
    keys, z = r.changes(row, align)
    assert z.shape == (96, 478, 3)
    assert np.all(z[:, keys.index("via.PT.gap"), 0] == 3)
    assert np.all(z[:, keys.index("via.signal.T"), 2] == -5)
    assert np.all(z[:, keys.index("early.PT.gap"), 0] == 2)


def test_bad_component_invalidates_joint_and_derived_tests():
    g = {k: {"matched": k != "early.36a"} for k in r.data.CONTROL + r.data.FRONT}
    flags = r.gate({"eligible": True}, g)
    assert flags["cut"] and not flags["via"] and not flags["early"]
    assert flags["extra"] and flags["all"]
    assert not any(r.gate({"eligible": False}, g).values())


def test_reciprocity_preserves_target_alignment_and_reverses_gap():
    checks = {}
    frames = {}
    for i in range(32):
        checks[i] = {"effects": ["a.signal.P", "a.PT.gap"]}
        for c in "AC" if i < 16 else "BD":
            pos = i % 8 < 4
            frames[f"{i}.{c}"] = {
                "tests": [{"pass": [True, pos]}, {"pass": [False, not pos]}]
            }
    _, v = r.aggregate(frames, checks)
    assert v["C.last"] == {"a.signal.P": 1, "a.PT.gap": 1}
    frames["15.C"]["tests"][1]["pass"][1] = False
    assert r.aggregate(frames, checks)[1]["C.last"]["a.PT.gap"] == 0


def test_vector_projection_can_overshoot_without_reproducing_source():
    z = np.ones((96, 2, 3))
    z[..., 2] = 3
    v = r.normalized({k: z for k in r.data.KEYS})
    assert v["early"]["T"]["toward"] == [1] * 3
    assert np.allclose(v["early"]["T"]["distance"], np.sqrt(2))
