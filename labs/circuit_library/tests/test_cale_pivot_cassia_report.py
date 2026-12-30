import numpy as np

from experiments.cale import pivot_cassia_report as r


def test_synthetic_trace_rebuilds_complements_and_rejects_a_changed_delta(monkeypatch):
    import pytest
    from test_cale_pivot_cassia_audit import audit_slice

    monkeypatch.setattr(r.p, "words", lambda i: [("BFGHIE", "EFGHIB")] * 96)

    def example(i):
        answers = r.truth(i)[::3].ravel()
        base = [
            [0, 3 if v == 33 else 1, 0, 0, 3, int(v), 50, 3, 2, 1 if v == 33 else 3]
            for v in answers
        ]
        tr = {
            "baseline": [row[:9] for row in base],
            "calls": [[1, 0]] * 9,
            "geometry": np.tile(np.eye(3), (2, 2, 1, 1)).tolist(),
            "paths": {
                key: {"gram": [np.eye(3).tolist()] * 2, "up": [[0] * 64] * 4}
                for key in r.p.EDGES
            },
        }
        row = {
            "baseline": base,
            "up": [0] * 64,
            "gate": [0] * 64,
            "prediction": np.where(answers == 33, 1, -1).tolist(),
            "gram": {key: [np.eye(5).tolist()] * 2 for key in r.p.MOVES},
            "arms": {key: [base] * (6 if key != "cut" else 5) for key in r.p.MOVES},
            "paths": {
                key: {
                    "lhs": [base] * 4,
                    "rhs": [base] * 4,
                    "delta": np.zeros((4, 64)).tolist(),
                }
                for key in r.p.PATHS
            },
        }
        return tr, row

    trace, jobs = map(list, zip(example(0), example(1), strict=True))
    r.verify(jobs[0], trace[0], (jobs[1], trace[1]), 0, 0)
    for z in [0, 1]:
        q, v = r.collect([jobs] * 3, [trace] * 3, 0, z)
        a, g = audit_slice(0, z, q, [trace] * 3, [jobs] * 3)
        assert (
            len(a) == 104
            and all(g.values())
            and all(np.array_equal(a[k], x) for k, x in v.items())
        )
    jobs[0]["paths"]["needM"]["delta"][3][18] = 1
    with pytest.raises(ValueError, match="write sign"):
        r.verify(jobs[0], trace[0], (jobs[1], trace[1]), 0, 0)


def test_interleave_keeps_both_arms_and_selects_the_correct_placement():
    a = np.arange(3 * 4 * 64 * 10).reshape(3, 4, 64, 10)
    for z in range(2):
        x = r.interleave(a, z)
        assert all(
            np.array_equal(row, a[n % 3, :, 2 * (n // 3) + z])
            for n, row in enumerate(x)
        )


def test_margin_counts_a_third_competitor_and_ties():
    x = np.zeros((4, 10))
    x[:, 1] = 2
    x[:, 9] = [3, 4, 2, 1]
    x[:, 5] = [41, 39, 33, 33]
    x[:, 7:9] = [[5, 3], [4, 2], [2, 2], [2, 1]]
    assert r.metrics(x, False).tolist() == [
        [-2, 1, -2, 0],
        [-2, 2, 2, 1],
        [-2, 0, 0, 0],
        [-2, -1, -1, 0],
    ]
    assert r.metrics(x, True)[:, 2].tolist() == [-3, -2, 0, 1]


def test_reader_errors_and_quarter_gate():
    v = np.zeros((96, 10))
    v[:, 5] = 33
    v[:, 7] = 1
    v[0, 7] = 0
    pred = -np.ones(96)
    pred[:4] = 1
    q = r.classify(v, pred, False)
    assert not q["passed"] and q["follow"] == 92 and q["top"] == 3 and q["ties"] == 1
    pred[0] = -1
    assert r.classify(v, pred, False)["passed"]


def test_no_direction_when_any_control_or_placement_fails():
    v = {f"{z}_up_{k}.gap": 1 for z in range(2) for k in r.p.FAMILIES}
    assert r.verdict(v, "up", "gap") == 1
    v["1_up_same.gap"] = 0
    assert r.verdict(v, "up", "gap") == 0
    g = np.tile(np.eye(5), (3, 1, 1))
    g[1, -1, -1] = 1.12
    assert (
        not r.direct_geometry(g)["peer"]["matched"]
        and r.direct_geometry(g)["rotate"]["matched"]
    )
