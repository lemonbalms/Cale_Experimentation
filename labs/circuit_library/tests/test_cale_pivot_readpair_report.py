import json

import numpy as np
import pytest

from experiments.cale import pivot_readpair_report as q

p = q.p


def test_best_non_a_survives_ties_and_crossings():
    a = np.zeros((6, 14))
    a[:, 3] = [32, 32, 33, 33, 32, 32]
    a[:, 5] = [8, 8, 8, 8, 8, 8]
    a[:, 6] = [7, 8, 6, 8, 6, 7]
    a[:, 9] = [8, 8, 6, 8, 8, 8]
    assert q.aligned(a, [-1, 0, 3, 0, -4, 1]).tolist() == [0, 0, 1, 0, -2, 2]


def test_pair_caliper_is_inclusive_without_replacement():
    x = np.array([7.0, 4.0, 5.0, 4.0])
    y = np.array([5.125, 4.0, 4.875, 7.25])
    assert q.match(x, y) == [(1, 1), (2, 2)]
    assert q.match(np.array([]), y) == []
    assert q.match(x, np.array([])) == []
    assert q.match(x, y[:1]) == [(2, 0)]


def test_threshold_counts_independent_sets_per_block():
    a = np.full((2, 3, 192), 4.0)
    ok = np.ones_like(a, dtype=bool)
    off = np.zeros_like(ok)
    a[0, :, 19:96] = 7
    w = q.natural(a, ok, off)
    assert not w["enough"] and w["blocks"][0]["low"] == {
        "items": 57,
        "sets": 19,
        "loss": [0, 0],
    }
    a[0, 1, 19] = 4
    assert q.natural(a, ok, off)["enough"]
    ok[1, 1, 19] = False
    assert not q.natural(a, ok, off)["enough"]


def test_calibration_does_not_count_original_misses_or_duplicate_roles():
    y = np.zeros((10, len(p.ARMS), 192, 14))
    y[..., 3] = 50
    y[..., 0] = y[..., 5] = 10
    y[..., 8] = 1
    y[..., 9] = 5
    y[0:3, 4, :, 9] = 10
    y[0:3, 4, :, 6] = 10
    y[5:8, 0, 0, 8] = 2
    doc = q.margin(y)
    assert doc["calibration"]["4"]["m63"]["wins"] == [573, 0]
    assert doc["calibration"]["5"]["m63"]["ties"] == [573, 0]
    assert doc["test4"]["ko"] == [95, 96] and doc["test4"]["en"] == [0, 0]


def test_rank_and_superiority_require_distinct_controls():
    z = np.zeros((len(p.ARMS), 192))
    for k in ("m63", "only.p2.1", "drop.p4.1"):
        z[p.ARMS.index(k)] = 2
    z[p.ARMS.index("only.h2.1")] = 1
    z[p.ARMS.index("only.h3.1")] = 1
    w = q.metric(z, np.ones((2, 192)))
    assert w["rank"] == 1 and w["passed"]["p2"] and w["interaction"] == 0
    assert not w["passed"]["drop"]
    z[p.ARMS.index("only.p0.1")] = 2
    assert not q.metric(z, np.ones((2, 192)))["passed"]["p2"]


def test_one_extra_loss_blocks_exact_reproduction():
    m = {"passed": {"group": True, "p2": True, "drop": True}}
    choice = {k: {"addedA": 0, "matchedA": 0, "lostA": 0} for k in p.ARMS}
    t = {
        "metrics": {"A-ref": m},
        "accuracy": {"pass": True},
        "choices": choice,
        "lesions": {"p2": {"intact": True}},
    }
    assert q.joint([t])["exact"] == []
    choice["m63"]["lostA"] = 1
    choice["only.p2.1"]["matchedA"] = 1
    assert q.joint([t])["exact"] == ["only.p2.1"]
    choice["only.p2.1"]["addedA"] = 1
    assert q.joint([t])["exact"] == []


def test_independent_verification_against_raw():
    path = p.ROOT / "pivot-readpair.json"
    if not path.exists():
        pytest.skip("run the checkpoint and report locally first")
    data = json.loads(path.read_bytes())
    report = q.run(p.ROOT)
    assert json.loads(json.dumps(q.r.stats.old.old.stable(report))) == data
    # Count every full-vocabulary A victory independently of the aggregate routines.
    y = np.stack([q.shard(p.ROOT, j)[0] for j in range(3)], axis=2).reshape(
        p.N, len(p.ARMS), 192, 14
    )
    gold = y[:, 0]
    win = (gold[..., 0] == gold[..., 5]) & (gold[..., 5] > gold[..., 6])
    for i in range(10):
        for j, k in enumerate(p.ARMS):
            z = y[i, j]
            lost = win[i] & (z[:, 9] > z[:, 6]) & (i % 5 != 3)
            assert int(lost.sum()) == data["rows"][i]["choices"][k]["lostA"]
    for lang, rng in enumerate((slice(0, 3), slice(5, 8))):
        both = win[:3] & win[5:8]
        for g in p.GAPS:
            shifted = y[rng, 4]
            v = shifted[..., 9] - gold[rng, ..., 9] + gold[rng, ..., 0] - g
            alt = np.where(
                shifted[..., 9] > shifted[..., 6], shifted[..., 6], shifted[..., 5]
            )
            record = data["margin"]["calibration"][str(g)]["m63"]
            assert int((both & (v > alt)).sum()) == record["wins"][lang]
            assert int((both & (v == alt)).sum()) == record["ties"][lang]
