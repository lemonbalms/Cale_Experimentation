"""Paired conditional effects, intervention order, and withheld data checks."""

import numpy as np
import pytest

from experiments.cale import keypath_plan as p
from experiments.cale import keypath_stats as report


def test_all_orders_split_complementary_effects_without_double_counting():
    table = {t: np.zeros((2, 96)) for t in p.TAGS}
    for name, z in table.items():
        if name[:2] == "bb":
            z[0] = 1
        z[1] = 2 * (name[2] == "b") - 3 * (name[1] == "b")
    total = report.keys(table)
    for i, pair in zip(p.SITES, [(0.5, 0), (0.5, -3), (0, 2)], strict=True):
        assert np.all(total[i] / 6 == np.array(pair)[:, None])


def test_high_minus_low_is_the_same_for_sites_but_cut_targets_old_for_keys():
    old = np.tile([3.0, 0, 0, 0], (96, 1))
    new = np.tile([0.0, 1, 0, 0], (96, 1))
    z = {k: old for k in p.ARMS}
    for pair in p.grid.PAIRS:
        z[f"pass.{pair}.35"] = new
        z[f"cut.{pair}.base"] = new
    for role in p.READS:
        if role.endswith("b"):
            z["pass.read." + role] = new
        else:
            z["cut.read." + role] = new
    raw, scales, info, _ = report.contrasts(z, np.tile([0, 1, 1, 0], (96, 1)))
    assert len(raw) == 113
    for mode in p.MODES:
        d = info[mode]
        for metric in ("route.35", "partial.k_after_v", "order.35", "key.35.v"):
            name = mode + "." + metric
            assert np.all(raw[name + ".choice"][0] == scales[name + ".choice"])
            assert np.all(raw[name + ".margin"][0] == 4)
        assert d["joint"]["gained"] == 96
        assert d["keys"]["27"]["average"]["net"] == 0
        assert d["keys"]["35"]["last"]["net"] == 96
        assert d["pairs"]["00"]["sites"]["35"]["bins"] == [96, 0, 0, 0]
        assert d["pairs"]["00"]["components"]["k_after_v"]["gained"] == 96
        assert np.all(raw[mode + ".attenuation.choice"][0] == 0)


def test_null_and_inconsistent_geometry_are_distinguished():
    row = {"v0": 1, "v1": 2, "v_cos": 1, "k0": 0, "k1": 1, "interaction": 1}
    result = report.geometry([row] * 96)
    assert result["nonzero"] == result["v_larger"] == 96
    with pytest.raises(ValueError, match="triangle"):
        report.geometry([row | {"v_cos": 0}] * 96)
    assert (
        report.geometry(
            [row | {"v0": 0, "k1": 2, "interaction": 2, "v_cos": None}] * 96
        )["cosines"]
        == 0
    )
