"""Reject incomplete data, mismatched cohorts and changed prompt prefixes."""

import pytest

from experiments.cale import pivot_littoral_verify as v


def test_position_counts_cannot_hide_changed_prefix_or_project_an_absent_change():
    data = {k: [[0] * 23 + [32] * 41 for _ in range(2)] for k in ("x", "k", "v")}
    v.changes(data)
    data["k"][0][22] = 1
    with pytest.raises(ValueError, match="prefix"):
        v.changes(data)
    data["k"][0][22] = 0
    data["x"][1][45] = 31
    with pytest.raises(ValueError, match="projected"):
        v.changes(data)


def test_shared_group_and_complement_checks_are_required(monkeypatch):
    monkeypatch.setattr(v.prior, "validate", lambda row, i, j, design: None)
    data = {k: [[0] * 64 for _ in range(2)] for k in ("x", "k", "v")}
    r = {"changed": data, "identicalSplices": 8, "groupChecks": 12}
    v.validate(r, 0, 0)
    for k in ("identicalSplices", "groupChecks"):
        with pytest.raises(ValueError, match="shared"):
            v.validate(dict(r, **{k: r[k] - 1}), 0, 0)
