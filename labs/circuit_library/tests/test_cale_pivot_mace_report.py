import numpy as np
import pytest
from test_cale_pivot_mace_audit import cell

from experiments.cale import pivot_mace_report as r


def test_factorial_reconstruction_recovers_a_pure_three_way_interaction():
    d = r.decompose(
        {key: np.array([8, 10]) * (1 + int(key == "111")) for key in r.p.VERTICES}
    )
    assert d["000"] == d["111"] == 9 and sum(d.values()) == 18


def test_attenuation_needs_both_contexts_and_strict_inequality():
    d = {"joint": [1, 0.2], "need_joint": [1, -0.4], "up": [1, 1], "need_up": [1, -1]}
    assert r.attenuated(d)
    d["need_joint"][1] = -0.5
    assert not r.attenuated(d)


def test_held_out_directions_cannot_be_declared_with_a_failed_control():
    words = {
        f"{z}_{fam}." + k: 1
        for z in range(2)
        for fam in r.p.FAMILIES
        for k in (
            "fixed.gap",
            "old_up",
            "new_up",
            "up.gap",
            "need_up.gap",
            "joint.gap",
            "need_joint.gap",
            "live.gap",
        )
    }
    words["1_peer.live.gap"] = 0
    d = r.decide(words, [{"attenuated": False}])
    assert (
        d["fixed"]
        and d["transmission"]
        and not d["reinforcing"]
        and not d["attenuated"]
    )


def test_all_placement_and_letter_controls_agree_with_independent_rebuild(monkeypatch):
    monkeypatch.setattr(r.p, "stems", lambda: ["GHIJEF"] * 192)

    def make(i):
        t = [ord(w[5 * (i % 2)]) - 33 for pair in r.p.words(i)[::3] for w in pair]

        def scores(q):
            return [
                [0, 3 + q if x == 33 else 1, 0, 0, 3 + q, int(x), 50, 3 + q, 2, 1]
                for x in t
            ]

        return {
            "baseline": scores(0),
            "calls": [[1, 0]] * 16,
            "geo": [{"energy": [3, 1, 0, 1, 0], "gram": np.eye(5).tolist()}] * 2,
            "g": [1] * 64,
            "u": [1] * 64,
            "arms": {
                k: {
                    "u": [j + 1] * 64,
                    "g": [1] * 64,
                    "fixed": [j] * 64,
                    "r38": [0] * 64,
                    "r39": [1] * 64,
                    "scores": {
                        b: scores(float(b == "111") * (j + 1))
                        for b in (*r.p.VERTICES[1:], "fixed")
                    },
                }
                for j, k in enumerate(r.p.ARMS)
            },
        }

    job = [make(i) for i in range(12)]
    for i, q in enumerate(job):
        r.verify(q, i, 0)
        for z in range(2):
            fr, flags, values = r.collect([job] * 3, i, z)
            data, ok = cell([job] * 3, i, z, fr)
            assert ok == flags and all(ok.values()) and len(data) == len(values) == 76
            for k in data:
                assert np.array_equal(values[k], data[k])
    job[0]["arms"]["left"]["r38"][0] = 2
    with pytest.raises(ValueError, match="grid"):
        r.verify(job[0], 0, 0)
