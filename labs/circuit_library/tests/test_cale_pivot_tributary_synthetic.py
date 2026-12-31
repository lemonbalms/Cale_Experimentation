"""A known causal toy example covering every condition without a model or private data."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_report as report
from experiments.cale import pivot_tributary_view as view


def synthetic(i, j):
    # A single head changes almost the full gap. A larger group only
    # changes half of the gap and its competing group does just as well.
    d = dict.fromkeys(p.NAMES, 0.0)
    d.update(whole=-4)
    for size in p.SIZES:
        for suffix in ("Peer", *p.ROT):
            d[f"{size}omit{suffix}"] = -4
        for suffix in ("",) if size == 1 else ("", "Peer"):
            d[f"{size}put{suffix}"] = -3 if size == 1 else -2
            d[f"{size}omit{suffix}"] = -1 if size == 1 else -2
            d[f"{size}block{suffix}"] = -2
    d["1blockB"] = -2
    ids = np.array(
        [ord(w[p.position(i)]) - 33 for pair in p.words(i)[j::3] for w in pair]
    )
    rival = np.array([ord(x) - 33 for pair in p.rival(i)[j::3] for x in pair])
    zero = np.zeros(64)

    def scores(diff):
        a = zero + 3.5 + diff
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
        "fixed": read,
        "checked": len(d),
        "restored": "1" * 64,
        "geometry": {k: gram(3) for k in report.audit.KEYS},
        "alignment": [[1] * 16 + [16]] * 2,
    }


def test_retain_every_context_and_never_promote_a_tied_competitor(monkeypatch):
    grid = [[synthetic(i, j) for i in range(p.HOLDOUT)] for j in range(3)]
    for j, worker in enumerate(grid):
        for i, row in enumerate(worker):
            report.audit.validate(row, i, j)
    frozen = report.audit.rank.choose(np.tile([1] * 16 + [16], (3, 2, 2, 1)))
    frozen["spec"] = p.spec()
    monkeypatch.setattr(report.audit, "load", lambda _: (grid, {"selection": frozen}))
    doc = report.run()
    for ctx in doc["summary"]:
        for scope, n in [("original", 16), ("mixed", 16), ("all", 32)]:
            rec = ctx[scope]
            assert rec["eligible"] == rec["n"] == n
            assert rec["ci"]["live.1omit"] == pytest.approx([-3] * 3)
            assert rec["ci"]["mlp.1put"] == pytest.approx([0] * 3)
            assert rec["live"]["events"]["whole"]["lost"] == 96 * n
            assert rec["live"]["recovery"]["1"]["recovered"] == 96 * n
            assert rec["live"]["recovery"]["1Peer"]["recovered"] == 0
            assert rec["live"]["recovery"]["1"]["both"] == 0
            for read in p.READS:
                assert rec[read]["verdict"]["1"] == {
                    "transfer": n,
                    "majority": n,
                    "weight": n,
                    "active": 0,
                }
                assert not any(rec[read]["verdict"]["4"].values())
    result = view.payload(json.loads(json.dumps(doc, allow_nan=False)))
    assert len(result["cells"]) == 96
    assert all(len(x["all"]["indices"]) == 32 for x in result["panels"])
    grid[2][2]["alignment"][1][0] = 0
    with pytest.raises(ValueError, match="heldout decomposition"):
        report.audit.validate(grid[2][2], 2, 2)
