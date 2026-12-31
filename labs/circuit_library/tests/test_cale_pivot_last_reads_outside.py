"""An absent letter, a changed answer and a tie are different events."""

from experiments.cale import pivot_last_reads_outside as x


def test_outside_ignores_ties_and_other_list_elements():
    for winner, unique, expect in [
        ("U", True, "U"),
        ("U", False, "tie"),
        ("B", True, "inside"),
        ("C", True, "inside"),
    ]:
        record = [0, 0, 0, ord(winner) - 33, 0, 1, 0 if unique else 1]
        assert x.external("ABCDEF", record) == expect


def test_counts_are_paired_and_stems_are_unique():
    events = [
        (7, "ABDEFG", "U", "U"),
        (7, "ABDEFG", "U", "C"),
        (8, "CABDEF", "tie", "U"),
        (9, "UABCDE", "inside", "inside"),
    ]
    assert x.totals(events) == [4, 1, 2, 3, 3, 2, 1, 1, 1, 2, 0, 1]


def test_same_aggregate_if_sources_available():
    import pytest

    root = x.p.ROOT
    if (
        not (root / "PIVOT_LAST_READS_OUTSIDE.md").exists()
        or not (root / "pivot-last-reads.json").exists()
    ):
        pytest.skip("private runs")
    result = x.table(root)
    assert result == (root / "PIVOT_LAST_READS_OUTSIDE.md").read_text()
    assert sum(line.startswith("| ") for line in result.splitlines()) == 2 + 8 * 11
