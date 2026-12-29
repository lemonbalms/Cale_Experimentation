import copy
import math

import numpy as np
import pytest

from experiments.cale import pivot_stride_report as r

p = r.p


def test_two_24_prefix_tails_and_default_strata():
    n = 81920
    denom = 40 * p.FAMILY
    rng = np.random.default_rng(520)
    values = rng.normal(size=(24, 3))
    x = np.random.default_rng(31).integers(0, 24, size=(n, 24), dtype=np.int32)
    lower = np.sort(values[x].mean(axis=1), axis=0)[(n - 1) // denom]
    assert np.allclose(
        r.trio_stats.continuous_lower(values, 31, n, denom=denom, strata=1), lower
    )
    y = np.tile([0, 1], 12)
    rank = next(
        i
        for i in range(25)
        if sum(math.comb(24, j) for j in range(i + 1)) * denom >= 2**24
    )
    assert r.trio_stats.exact_lower(y, denom=denom, strata=1) == rank / 24
    with pytest.raises(ValueError, match="discrete units"):
        r.trio_stats.exact_lower(y, denom=denom)
    with pytest.raises(ValueError, match="strata"):
        r.trio_stats.evaluate({}, strata=2)


def test_prefixed_hypotheses_do_not_pool_letter_roles():
    x = {k: np.ones((96, 17, 2, 2), int) for k in ("pair", "donor", "loss")}
    for key in p.GROUPS:
        s = p.Study(key)
        z = copy.deepcopy(x)
        z["pair"][:24, s.I["equal"], 0, 1] += 2
        z["pair"][24:, s.I["equal"], 1, 1] += 3
        broad = r.terms(s, z)
        narrow = r.pair_tests(s, z)
        assert len(broad) + len(narrow) == (110 if key == "stride" else 132)
        assert np.array_equal(narrow["response.forward.margin"][0], np.full(24, 2))
        assert np.array_equal(narrow["response.reverse.margin"][0], np.full(24, -2))
        assert broad["increment.rest.0.margin"][0].sum() == 48
        assert broad["increment.rest.1.margin"][0].sum() == 216
        if key == "reread":
            assert broad["only37.direct.1.margin"][0].sum() == 0
            z["pair"][:, s.I["cut36"], 0, 1] += 1
            assert np.all(r.terms(s, z)["cut37.direct.0.margin"][0] == 1)


def test_assertion_loses_eligibility_without_controls_and_repairs():
    for key in p.GROUPS:
        s = p.Study(key)
        z = {k: np.zeros((96, 17, 2, 2), int) for k in ("pair", "donor", "loss")}
        tests = {k: {"pass": True} for k in r.terms(s, z)}
        gates = {"clean": [{"pass": True}]}
        geom = {
            k: {
                m: [{"bad": 0}, {"bad": 0}]
                for m in ("equal", "high", "half", "add", "companions")
            }
            for k in ("movements", "controls")
        }
        dmg = [[96, 96] for _ in p.TIMES]
        assert all(r.verdict(s, gates, geom, tests, dmg).values())
        if key == "stride":
            geom["controls"]["add"][1]["bad"] = 1
            assert not r.verdict(s, gates, geom, tests, dmg)["increment.margin"]
        else:
            dmg[2] = [96, 0]
            assert not r.verdict(s, gates, geom, tests, dmg)["route36.margin"]
            assert r.verdict(s, gates, geom, tests, dmg)["route37.margin"]
        geom["movements"]["equal"][1]["bad"] = 1
        assert not r.verdict(s, gates, geom, tests, dmg)["equal_size"]


@pytest.mark.parametrize("key", ["stride", "reread"])
def test_raw_repair_and_layer_identity(key):
    s = p.Study(key)
    rows, _, _, fit, _ = r.r.read(
        p.ROOT, study=s, key=key, width=4 if key == "stride" else 2
    )
    panel = rows[:96]
    x, _, geom, _, _ = r.analyze(s, s.samples()[1], panel, fit)
    tests = r.pair_tests(s, x)
    assert np.array_equal(
        tests["initial.forward.margin"][0] + tests["response.forward.margin"][0],
        tests["final.forward.margin"][0],
    )
    assert geom["movements"]["equal"][1]["bad"] == 0
    t = copy.deepcopy(panel[0])
    dirty = [t, *panel[1:]]
    t["lens"][-1][1][1][0][0][0] += 1
    with pytest.raises(ValueError, match="final readout"):
        r.trajectories(s, dirty)
    t["lens"] = copy.deepcopy(panel[0]["lens"])
    if key == "reread":
        t["lens"][0][1][s.I["cut38"]][0][0][0] += 1
        with pytest.raises(ValueError, match="premature read"):
            r.trajectories(s, dirty)
        t["recovery"][2][1][0][1] = -1
        with pytest.raises(ValueError, match="repair size"):
            r.trajectories(s, dirty)
    t["reads"][2][1][s.I["rest"]][0][0][0] = 1
    with pytest.raises(ValueError, match="rest edited"):
        r.geometry(s, dirty, fit)
