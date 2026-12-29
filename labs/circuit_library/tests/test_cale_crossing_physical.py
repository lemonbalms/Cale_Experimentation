"""The physical intervention phase must not borrow unmeasured positional arms."""

from experiments.cale import crossing_report as report


def test_physical_report_matches_raw_and_retains_missing_positions():
    data = report.main(report.p.ROOT, physical=True)
    assert data == report.preflight.read(report.p.ROOT / "crossing-physical.json")
    assert data["physical_only"] and data["unrun_position_tests_per_group"] == 66
    for group, expected in (("251", 28), ("252", 31)):
        cohort = data["groups"][group]
        assert cohort["balanced"]["write"]["both_orders"] == [expected, 0]
        assert len(cohort["tests"]) == 40
        assert not any(k.startswith("route.") for k in cohort["tests"])
        assert cohort["paired"]["clean"]["retained"][0][0] == [96, 96]
