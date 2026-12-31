"""Neither a simultaneous gain and loss nor a common offset implies a swap."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_pairs as r


def test_both_original_decisions_must_cross_on_the_same_pair():
    won = [5, 1, 32, 40, 5, 3, 3, 3]
    lost = [2, 1, 40, 32, 3, 2, 3, 3]
    a = np.array([[won, won, lost, won], [lost, lost, lost, won]], float)
    b = np.array([[lost, won, won, lost], [lost, won, lost, won]], float)
    s = r.inspect(a, b)
    assert s["one"] == 2 and s["wrongToRight"] == s["rightToWrong"] == 1
    assert s["bothDirections"] == s["neitherDirection"] == 0
    assert s["lostFromBoth"] == s["gainedFromNeither"] == 1
    assert r.inspect(a, a[::-1])["bothDirections"] == 2


def test_transport_distinguishes_common_motion_from_true_exchange():
    x = np.array([[1.0, -2, 5], [0, 3, 5]])
    assert r.transport(x, x)["remaining"] == 1
    assert r.transport(x, x[::-1])["remaining"] == 0
    assert r.transport(x, x + 5)["scale"] == 0
    assert r.transport(x, x + 5)["remaining"] > 1
    assert r.transport(x, x[::-1] + 5)["scale"] == 1
    assert r.transport(x, x[::-1] + 5)["remaining"] > 0
    assert r.transport(x * 0, x * 0)["scale"] is None


def test_score_offset_follows_the_requested_end_and_separates_ties():
    y = np.array(
        [
            [
                [1, 0, 35, 33, 3, 1, 0, 1],
                [1, 0, 37, 36, 3, 1, 0, 1],
                [1, 0, 39, 33, 3, 1, 0, 1],
                [1, 0, 35, 33, 1, 1, 0, 1],
            ]
        ]
    )
    ids = np.tile(np.arange(33, 39), (4, 1))
    ids[1] = ids[1, ::-1]
    roles = r.offsets(y, ids)
    assert roles["near"].tolist() == [[False, True, False, False]]
    assert roles["otherInterior"].tolist() == [[True, False, False, False]]
    assert roles["outside"].tolist() == [[False, False, True, False]]
    assert roles["tied"].tolist() == [[False, False, False, True]]


def test_pairs_and_prespecified_marginals_agree():
    f = p.ROOT / "pivot-waypoint-pairs.json"
    if not f.exists():
        pytest.skip("no private pair audit")
    d = json.loads(f.read_bytes())
    report = json.loads((p.ROOT / "pivot-waypoint.json").read_bytes())
    assert d["postHoc"] is True
    for j, ctx in enumerate(d["contexts"]):
        assert ctx["sources"] == report["sources"][j]["hashes"]
        expected = report["backgrounds"][j]
        for field in ("live", "direct"):
            assert set(ctx[field]) == set(expected[field])
            for k, v in ctx[field].items():
                assert v["both"] == expected["common"]
                assert v["lost"] == expected[field][k]["lost"]
                assert v["gained"] == expected[field][k]["gained"]
                sums = np.sum(
                    [x for z in v["errors"].values() for x in z.values()], axis=0
                )
                assert sums.tolist() == [
                    v["one"] + 2 * v["neither"],
                    v["gained"],
                    v["lost"],
                ]
                assert v["bothDirections"] <= min(v["rightToWrong"], v["wrongToRight"])
