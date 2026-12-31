import json

import numpy as np
import pytest

from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_crossflow_limits as limits


def test_thresholds_and_different_changed_items_despite_equal_totals():
    x = np.array([[1.0, 0, 1, 0, 1, 0, 1, 0]] * 96)
    a = x.copy()
    b = x.copy()
    a[:8, 0] = 0
    b[16:24, 0] = 0
    assert limits.eligibility(a)["wins"] == 88
    assert not limits.eligibility(a)["ok"]
    assert limits.overlap(x, a, b) == {
        "commonLoss": 0,
        "commonGain": 0,
        "same": 80,
        "n": 96,
    }
    a[0, 0] = 1
    assert limits.eligibility(a)["ok"]
    a[:, 5] = 1
    assert limits.eligibility(a)["wins"] == 0


@pytest.mark.skipif(
    not (p.ROOT / "pivot-crossflow.json").exists(), reason="local measurements"
)
def test_paired_gates_cover_every_context():
    doc = json.loads((p.ROOT / "pivot-crossflow.json").read_bytes())
    result = limits.inspect(p.ROOT, doc)
    for n, row in enumerate(doc["rows"]):
        assert all(result["gates"][i]["ok"] for i in [n, n ^ 2]) == row["eligible"]
    for c, context in enumerate(result["overlap"]):
        for r, rec in context.items():
            totals = doc["summary"][c][r]["events"]
            changes = sum(
                totals[k][f] for k in ("swap", "value") for f in ("lost", "gained")
            )
            assert rec["n"] == 3072
            assert 3072 - rec["same"] == changes - 2 * (
                rec["commonGain"] + rec["commonLoss"]
            )
