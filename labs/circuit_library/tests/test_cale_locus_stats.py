"""Relabelings share the list, and each rescue has its own matched baseline."""

import numpy as np

from experiments.cale import locus_stats as s


def test_weight_effects_avoid_pseudoreplication():
    z = {k: np.ones((6, 96)) for k in s.p.WEIGHTS}
    z["erase.all"] *= 0
    z["erase.only55"] *= 0
    z["sham1.all"] *= 0.5
    z["sham1.keep55"] *= 0.75
    t = {}
    s.weight_tests(t, z)
    assert len(t) == 60
    assert (
        t["physical.clean.joint"][1] == 0.5 and t["physical.clean.swing.margin"][1] == 8
    )
    assert np.all(t["only.other.joint"][0] == 1)
    assert np.all(t["keep.sham1.native"][0] == 0.75)
    assert np.all(t["physical.clean.slots"][0] == 0)
    assert t["second.choice"][1] == -0.2
    assert np.all(t["match.only.joint"][0] == 0)
    rows = [
        {
            "paths": {
                m: {
                    k: ([0, 1, 2, 0] if k == "value" else [0, 2, 1, 0])
                    for k in s.p.PATHS
                }
                for m in s.p.MODES
            }
        }
    ] * 96
    for m in s.p.MODES:
        results, parts = s.key_metrics(rows, np.tile([1, 2, 2, 1], (96, 1)), m)
        s.key_tests(t, m, results)
        assert parts["full"]["wins"] == (96 if m == "cut" else 0)
        assert np.all(t[m + ".key.value.choice"][0] == (1 if m == "cut" else -1))
    assert len(t) == 104
