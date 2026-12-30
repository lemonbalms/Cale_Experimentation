"""Separate presentation changes and ties from strict partner decisions."""

import pytest

from experiments.cale import pivot_sorrel_competitors as c


def test_competitor_identity_never_overrides_a_tie():
    for k, tag in [
        (32, "A"),
        (34, "C"),
        (332, "markup"),
        (357, "space_A"),
        (70, "other"),
    ]:
        assert c.outcome([0] * 5 + [k, 99, 18, 17]) == tag
        assert c.outcome([0] * 5 + [k, 99, 18, 18]) == "tie"


@pytest.mark.skipif(
    not (c.p.ROOT / "pivot-sorrel.json").is_file(), reason="requires local measurements"
)
def test_recorded_presentation_switch_is_unique():
    report = c.main()
    assert report["switches"] == [[7, [32, 357, 24.875, 24.5], [357, 32, 24.5, 24]]]
    # One tied winner per panel also has 332 as the first returned ID.
    for panel, n in zip(c.p.PANELS[:2], (9, 7), strict=True):
        assert report["from_PT"][panel]["PT"]["markup->markup"] == n
