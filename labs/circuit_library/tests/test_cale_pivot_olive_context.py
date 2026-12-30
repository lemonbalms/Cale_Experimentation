"""Preserve list-level weighting across contexts and keep the two endings separate."""

import numpy as np
import pytest

from experiments.cale import pivot_olive_context as ctx


def test_marker_count_keeps_both_endings_and_averages_within_stem():
    rows = [
        ("EFGHIB", "EFGHID"),
        ("EAGHID", "EAGHIB"),
        ("EACHIB", "EACHID"),
        ("FKACID", "FKACIB"),
    ]
    x = np.arange(32).reshape(4, 4, 2)
    out = ctx.summarize(rows, "BD", {"BD.open": x})
    assert [v["stems"] for v in out.values()] == [1, 1, 2]
    assert out["2"]["margin"]["BD.open"] == {"B": 17.0, "D": 18.0}
    with pytest.raises(ValueError, match="design"):
        ctx.summarize(rows, "BD", {"BD.open": x[:3]})
    with pytest.raises(ValueError, match="pair"):
        ctx.summarize(rows, "AC", {"BD.open": x})
