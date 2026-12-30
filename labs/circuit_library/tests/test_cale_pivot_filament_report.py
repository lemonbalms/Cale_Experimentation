import pytest

from experiments.cale import pivot_filament_report as r


def test_unbound_calibration_is_rejected():
    with pytest.raises(ValueError, match="fitted vector"):
        r.validate(
            {"projection": [], "scores": {}, "turns": {}, "digest": "stale"}, "current"
        )


def test_strict_coverage_and_predefined_comparisons():
    p = r.p
    assert 24 * (5 + 9 * len(p.PROBES) + 8 * (len(p.ARMS) - 1) + 2) == 3480 <= p.FAMILY
    assert p.PROBES["axis"] == ("axis", "rest", "back")
    assert p.PROBES["constant"] == ("constant", "subtract", "reverse")
