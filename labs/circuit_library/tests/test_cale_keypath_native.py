"""Original panels must still match the gate sealed before all fresh interventions."""

import pytest

from experiments.cale import keypath_report as report


def test_both_cohorts_are_eligible_and_rechecked(monkeypatch):
    p = report.p
    gate = report.authorize(p.ROOT)
    assert report.data.main(p.ROOT) == gate
    assert len(gate["hashes"]) == 12
    for g in gate["groups"].values():
        assert (
            min(g["counts"]) >= 72 and min(g["pairs"]) >= 64 and g["prefix"] == [96] * 4
        )
    monkeypatch.setattr(report, "NATIVE", "0" * 64)
    with pytest.raises(ValueError, match="original gate"):
        report.authorize(p.ROOT)
