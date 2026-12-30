import numpy as np
import pytest
from test_cale_pivot_clary_audit import cell

from experiments.cale import pivot_clary_report as r


def test_four_way_term_only():
    d = r.decompose(
        {key: np.array([8, 10]) * (1 + int(key == "1111")) for key in r.p.VERTICES}
    )
    assert d["0000"] == d["1111"] == 9 and sum(d.values()) == 18


def test_majority_needs_both_contrasts_in_every_cell_and_all_controls():
    words = {
        f"{z}_{fam}.{k}.gap": -1
        for z in (0, 1)
        for fam in r.p.FAMILIES
        for k in r.p.PAIRS
    }
    row = {"means": {k: [-2 if k == "total" else -1] for k in r.p.PAIRS}}
    assert r.decide(words, [row])["majority"] == list("AMTL")
    row["means"]["needA"] = [-0.99]
    words["1_peer.putL.gap"] = 0
    got = r.decide(words, [row])
    assert got["majority"] == list("MT") and got["direct"] == list("AMT")


def test_loss_ties_count_once_and_missing_endpoints_are_outside():
    y = np.zeros((4, 13))
    y[:, [0, 11]] = 3
    x = y.copy()
    x[:, 0] = 0
    x[0, 1] = x[1, 4] = x[2, 7] = x[2, 1] = x[3, 12] = 3
    assert r.lost(y, x) == [1, 1, 1, 1]


def test_all_token_layouts_and_route_invariants(monkeypatch):
    monkeypatch.setattr(r.p, "stems", lambda: ["GHIJEF"] * 192)

    def make(i):
        targets = [ord(w[5 * (i % 2)]) - 33 for pair in r.p.words(i)[::3] for w in pair]

        def scores(q):
            return [
                [
                    3 + q,
                    1,
                    3 + q if x == 33 else 1,
                    0,
                    0,
                    0,
                    0,
                    2,
                    420,
                    x,
                    420,
                    3 + q,
                    2,
                ]
                for x in targets
            ]

        return {
            "baseline": scores(0),
            "calls": [[1, 0]] * 8,
            "propagated": 40,
            "geo": [{"energy": [3, 1, 0, 1, 0], "gram": np.eye(5).tolist()}] * 2,
            "arms": {
                k: {
                    "r38": {"swap": [0] * 64, "order": [1] * 64},
                    "r39": {"swap": [1] * 64, "order": [0] * 64},
                    "scores": {
                        b: scores(float(b in ("1111", "38set")) * (j + 1))
                        for b in r.p.SCORES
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
            assert ok == flags and all(ok.values()) and len(values) == len(data) == 406
            for key in values:
                assert np.array_equal(values[key], data[key])
    job[0]["arms"]["axis"]["r38"]["swap"][0] = 1
    with pytest.raises(ValueError, match="routes"):
        r.verify(job[0], 0, 0)
    job[1]["arms"]["axis"]["scores"]["38set"][0][0] += 1
    with pytest.raises(ValueError, match="stable selection"):
        r.verify(job[1], 1, 0)
    job[2]["baseline"][0][8] = 33
    with pytest.raises(ValueError, match="token identities"):
        r.verify(job[2], 2, 0)
