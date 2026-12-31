"""End-to-end synthetic design with distinct workers, stages and endpoint order."""

import numpy as np

from experiments.cale import pivot_newline as p
from experiments.cale import pivot_newline_report as report


def worker(j):
    # Known slopes for a second newline circuit with head-specific scale.
    ids = 3 * np.repeat(np.arange(32), 2) + j
    magnitude = (ids + 1) * (1 + np.arange(64) % 2) / 1000
    scores = {}
    local = {}
    for h in p.HEADS:
        directions = []
        for q, g, k, v in p.CORNERS:
            delta = (
                q
                * (61 in p.SITES[v])
                * (2 * (61 in p.SITES[k]) - 1)
                * magnitude
                * (h - 5)
            )
            directions.append(delta)
            gap = 5 - (g + 1) * delta
            a = np.zeros((64, 8))
            a[:, 0] = a[:, 4] = gap
            scores[p.arm(h, q, g, k, v)] = a
        pre = 5 - np.stack(directions)
        local[str(h)] = np.stack([pre, 2 * pre])
    changed = {k: [[0] * 23 + [32] * 41 for _ in (0, 1)] for k in ("x", "k", "v")}
    return [
        {"live": scores, "fixed": scores, "local": local, "changed": changed}
        for _ in range(24)
    ]


def test_worker_order_and_two_site_bootstrap_match_item_level_truth():
    jobs = [worker(j) for j in range(3)]
    cells = [
        report.cell(jobs, i, z) for i in (0, 1, 2, 3, 12, 13, 14, 15) for z in (0, 1)
    ]
    a, b = cells[0]
    assert a["live"]["7"]["verdict"]["both.confirmed"]
    assert a["live"]["7"]["verdict"]["both.specific"]
    assert a["paired"]["shared"] == 96
    assert a["changed"]["v"] == [0] * 23 + [96] * 41
    assert not a["live"]["6"]["verdict"]["exceedsSibling"]
    assert (
        a["live"]["7"]["means"]["map.assistant.assistant"]
        == a["live"]["7"]["means"]["whole"]
    )
    expected = 4 * np.arange(1, 97) / 1000
    for stage, scale in (("pre", 1), ("post", 2), ("live", 1), ("fixed", 1)):
        assert np.allclose(b[stage, "7"]["whole"], expected * scale)
        assert np.allclose(cells[1][1][stage, "7"]["whole"], expected * scale * 2)
    assert np.allclose(a["live"]["scores"]["native"], [5, 5, 5])
    f = report.fit(cells, "live", "7")["value.put"]
    assert f["sumToJoint"]["mae"] == 0 and f["jointToWhole"]["mae"] == 0
    assert np.isclose(f["earlyToWhole"]["relative"], 1)
    # Two artificial resamples read the very first and the last stem in each block.
    weights = np.zeros((2, 192))
    weights[0, 0] = weights[0, 96] = weights[1, 95] = weights[1, 191] = 0.5
    result = report.core.summarize(cells, weights, p)
    assert result["eligible"] == 16
    assert result["live"]["events"]["native"]["wins"] == 1536
    head = result["live"]["7"]
    assert head["verdict"]["reversal"] == 16
    assert head["flips"]["gateFlip"] == 1536
    assert head["counts"]["key.put.assistant"]["positive"] == 16
    assert np.isclose(
        head["ci"]["whole"][1], np.mean(expected * 1.5), rtol=0, atol=1e-14
    )
    assert np.allclose(
        head["ci"]["whole"][::2], np.quantile(expected[[0, -1]] * 1.5, [0.025, 0.975])
    )
