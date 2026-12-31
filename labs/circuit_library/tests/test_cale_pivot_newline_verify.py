"""All three independent identity checks must accompany each direction."""

import pytest

from experiments.cale import pivot_newline_verify as v


def test_refuse_missing_pair_checks_and_earlier_jobs(monkeypatch):
    assert len(set(v.TOKENS + v.last.TOKENS)) == 6
    seen = []
    monkeypatch.setattr(v.last.prior, "validate", lambda r, i, j, d: seen.append(d))
    row = {
        "changed": {k: [[0] * 64 for _ in range(2)] for k in ("x", "k", "v")},
        "groupChecks": 12,
        "identicalSplices": 8,
        "pairSplices": 24,
    }
    v.validate(row, 0, 0)
    assert seen == [v.p]
    for name in ("pairSplices", "groupChecks", "identicalSplices"):
        with pytest.raises(ValueError, match="joint identity"):
            v.validate(dict(row, **{name: row[name] - 1}), 0, 0)
