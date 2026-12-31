import numpy as np
import pytest
from test_cale_pivot_lovage_audit import cell, displaced

from experiments.cale import pivot_lovage_report as r


def test_original_runner_ties_and_new_winners_count_separately():
    y = np.array([[3, 2, 1, 3, 33, 99, 3, 1]] * 5)
    x = y.copy()
    x[:, 4] = 99
    x[:, 5] = 33
    x[:, 0] = 1
    x[1, 4] = 101
    x[2, 6] = 1
    y[4, 6] = y[4, 0] = 5
    counts = np.array([1, 1, 1, 2, 1])
    d = r.strata(y, x, counts)
    assert d == displaced(y, x, [33] * 5, counts)
    assert (
        d["newTies"],
        d["multiple"],
        d["different"],
        d["same"],
        d["lostN"],
        d["sameN"],
    ) == (1, 1, 1, 2, 4, 1)


def test_both_rate_checks_and_minimum_eligible_required():
    b = {"narrow": 20, "wide": 40, "lostN": 9, "lostW": 1, "same": 8, "different": 2}
    x = {**b, "lostN": 0}
    assert r.passed(b, x)
    assert not r.passed({**b, "same": 7}, x)
    assert not r.passed({**b, "same": 7, "different": 3}, x)
    assert not r.passed({**b, "lostW": 18}, x)
    assert not r.passed(b, b)


def test_both_direct_backgrounds_and_stream_controls_required():
    words = {
        f"{z}_{fam}.{k}.{field}": -1
        for z in (0, 1)
        for fam in r.p.FAMILIES
        for k in r.p.PAIRS
        for field in r.p.FIELDS
    }
    row = {"means": {k: [-2] for k in r.p.PAIRS}}
    row["means"]["dNeedmix2"] = [-0.8]
    words["0_peer.pOnlyvalue.gap"] = 0
    d = r.decide(words, [row])
    assert "mix2" in d["gap"] and "mix2" not in d["majority"]
    assert "raw1" in d["gap"] and "raw1" not in d["majority"]
    assert "value" not in d["gap"] and "value" in d["frozen"]


def test_raw_worker_permutation_and_vocabulary_holds(monkeypatch):
    monkeypatch.setattr(r.p, "stems", lambda: ["GHIJEF"] * 192)

    def make(i):
        t = [ord(w[5 * (i % 2)]) - 33 for pair in r.p.words(i)[::3] for w in pair]

        def scores(q):
            return [
                [3 + q, 0, 1, (3 + q if x == 33 else 0), x, 99, 3 + q, 1] for x in t
            ]

        return {
            "baseline": scores(0),
            "calls": [[1, 0]] * 8,
            "second_count": [1] * 64,
            "geo": [{"energy": [3, 1, 0, 1, 0], "gram": np.eye(5).tolist()}] * 2,
            "arms": {
                k: {
                    "scores": {
                        name: scores((j + 1) * int(name in ("p1", "d1")))
                        for name in r.p.SCORES
                    },
                    "stats": {mode: [[3, 1, 0, 0]] * 64 for mode in "pd"},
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
            assert ok == flags and all(ok.values()) and len(values) == len(data) == 440
            for key in values:
                assert np.array_equal(values[key], data[key])
    job[0]["baseline"][0][2] = 0
    with pytest.raises(ValueError, match="frozen"):
        r.verify(job[0], 0, 0)
    job[1]["arms"]["axis"]["scores"]["p+Brow"][0][2] = 0
    with pytest.raises(ValueError, match="row intervention"):
        r.verify(job[1], 1, 0)
    job[2]["second_count"][1] = 0
    with pytest.raises(ValueError, match="multiplicity"):
        r.verify(job[2], 2, 0)
