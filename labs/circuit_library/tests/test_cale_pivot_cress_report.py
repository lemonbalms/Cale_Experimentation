import numpy as np

from experiments.cale import pivot_cress_report as r


def test_rebuild_each_blind_control_on_same_changed_and_absent_lists(monkeypatch):
    import pytest
    from test_cale_pivot_cress_audit import slice_stats

    monkeypatch.setattr(r.p, "stems", lambda: ["GHIJEF"] * 192)

    def example(i):
        t = r.truth(i)[::3].ravel()
        b = [[0, 3 if x == 33 else 1, 0, 0, 3, int(x), 50, 3, 2, 1] for x in t]
        tr = {
            "baseline": [a[:9] for a in b],
            "geometry": np.tile(np.eye(3), (2, 2, 1, 1)).tolist(),
            "calls": [[1, 0]] * 9,
            "full": [1] * 64,
            "paths": {
                name: {
                    "up": [[2] * 64] * 5,
                    "geo": [{"gram": np.eye(5).tolist(), "energy": [3, 1, 0, 1, 0]}]
                    * 2,
                }
                for name in r.p.PATHS
            },
        }
        q = {
            "baseline": b,
            "up": [2] * 64,
            "gate": [0] * 64,
            "other": [3] * 64,
            "fixed": r.bf(-1.4957150512491353),
            "prediction": np.where(t == 33, 1, -1).tolist(),
            "products": {name: [0] * 64 for name in r.p.MOVES},
            "arms": {k: b for k in r.p.MOVES},
            "paths": {k: [b] * 5 for k in r.p.PATHS},
            "full": b,
        }
        return tr, q

    tr, jobs = map(list, zip(*(example(i) for i in range(12)), strict=True))
    for i in range(12):
        q = jobs[i]
        r.verify(q, tr[i], (jobs[i ^ 1], tr[i ^ 1]), i, 0)
        for z in (0, 1):
            frame, values, moves = r.collect([jobs] * 3, [tr] * 3, i, z)
            alt, flags, raw = slice_stats(i, z, [jobs] * 3, [tr] * 3, frame)
            assert (
                np.array_equal(moves, raw) and len(values) == 24 and all(flags.values())
            )
            for k in values:
                assert np.array_equal(values[k], alt[k])
    jobs[0]["products"]["up"][0] = 1
    with pytest.raises(ValueError, match="product"):
        r.verify(jobs[0], tr[0], (jobs[1], tr[1]), 0, 0)


def test_gap_uses_real_rival_even_if_neither_end_is_b():
    y = np.zeros((3, 10))
    y[:, 1] = 1
    y[:, 4] = [4, 4, 3]
    y[:, 9] = [2, 4, 2]
    y[:, 7:9] = [[4, 3], [4, 4], [4, 3]]
    assert r.metrics(y, False).tolist() == [
        [-1, 2, 1, 1],
        [-1, 0, 0, 0],
        [-1, 1, -1, 0],
    ]


def test_majority_requires_both_directions_in_every_slice():
    row = {
        "means": {
            "full": [0, 1, 0, 0, 2],
            "part": [0, 0.5, 0, 0, 1],
            "need": [0, 0.75, 0, 0, 1.9],
        }
    }
    assert r.majority([row])
    row["means"]["need"][-1] = 0.99
    assert not r.majority([row])
    row["means"]["full"][-1] = 0
    assert not r.majority([row])


def test_cancellation_is_strict_and_independent_of_sign():
    assert r.cancellation([-10, 1, 4.9])
    assert not r.cancellation([-10, 1, -5])
    assert not r.cancellation([0, 0, 0])


def test_failed_panel_or_peer_cannot_be_hidden_by_a_favorable_other_slice():
    v = {
        f"{z}_part_{family}.scalar": 1 for family in ("rotate", "peer") for z in (0, 1)
    }
    assert r.consensus(v, "part", "scalar") == 1
    v["1_part_peer.scalar"] = 0
    assert r.consensus(v, "part", "scalar") == 0
