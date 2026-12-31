"""A known causal toy example covering every condition without a model or private data."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_crossflow_report as report
from experiments.cale import pivot_crossflow_view as view


def synthetic(i, j):
    # The feature vector accounts for the entire gap change. The between-stream
    # control is just as big. Only the donor's sentence frame changes head sign.
    d = dict.fromkeys(p.NAMES, 0.0)
    d.update(swap=-4, value=-4, betweenR=-4, betweenL=4, cue=-2)
    for h, name in enumerate(("put22", *p.CROSS)):
        d[name] = 1 if (p.indices(i)[2] ^ h) & 2 else -1
    for k in ("21", "23", "R", "L"):
        d["hold" + k] = d["swap"]
    d["hold22"] = d["swap"] - d["put22"]
    ids = np.array(
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[j::3] for w in pair]
    )
    rival = np.array([ord(x) - 33 for pair in p.rival(i)[j::3] for x in pair])
    zero = np.zeros(64)

    def scores(diff):
        a = zero + 3 + diff
        return np.column_stack(
            [
                a,
                zero,
                np.where(a > 0, ids, rival),
                np.where(a > 0, rival, ids),
                np.maximum(a, zero),
                np.minimum(a, zero),
                a,
                zero,
            ]
        ).tolist()

    def gram(n):
        axes = np.eye(n)
        vectors = np.vstack(
            (axes[0], np.stack([axes[1:], -axes[1:]], 1).reshape(-1, n))
        )
        return [32 * vectors @ vectors.T] * 2

    read = {k: scores(v) for k, v in d.items()}
    return {
        "live": read,
        "axis": read,
        "checked": len(d),
        "restored": "1" * 64,
        "alpha": {k: zero + v for k, v in d.items()},
        "geometry": {k: gram(4 if k == "source" else 2) for k in report.audit.KINDS},
        "errors": {k: [[1, 0]] * 64 for k in p.CROSS},
        "span": [[[1, 1]] * 3 + [[1, 0]] * 4] * 64,
        "coupling": {k: [[1, 1, 0]] * 64 for k in ("21", "22", "23")},
    }


def test_known_effects_and_ineligible_mismatches(monkeypatch):
    assert len(p.stems()) == 192
    grid = [[synthetic(i, j) for i in range(48)] for j in range(3)]
    for j, worker in enumerate(grid):
        for i, row in enumerate(worker):
            report.audit.validate(row, i, j)
            report.audit.transfer(worker, i)
    monkeypatch.setattr(report.audit, "load", lambda _: (grid, {}))
    doc = report.run()
    for info in doc["summary"]:
        assert info["eligible"] == 32
        assert info["span"]["between"] == pytest.approx([1, 1, 1])
        assert info["span"]["joint"] == pytest.approx([0, 0, 0])
        for read in p.READS:
            v = info[read]["native"]
            assert v["wording"] == {"original": 2, "frame": 2, "verb": 0}
            assert v["cells"] == {"feature": 32, "value": 32, "gain": 0}
            assert v["passes"]["negative"]["total"] == 0
            assert v["passes"]["negative"]["withinOnly"] == 32
            assert v["ci"]["swap"] == pytest.approx([-4] * 3)
            assert info[read]["events"]["swap"]["lost"] == 3072
            for block in v["blocks"]:
                assert block["tests"]["sourceFrame"]["positive"]["passed"]
                assert not block["tests"]["receiverFrame"]["positive"]["passed"]
    payload = view.payload(json.loads(json.dumps(doc, allow_nan=False)))
    assert len(payload["cells"]) == 96
    bad = grid[0][0]
    bad["span"] = [[[1, 2]] * 7] * 64
    with pytest.raises(ValueError, match="projection span"):
        report.audit.validate(bad, 0, 0)
