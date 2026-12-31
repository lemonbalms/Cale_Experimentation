import json

import pytest

from experiments.cale import pivot_lagflow_view as view


def test_tables_reproduce_measurements():
    path = view.ROOT / "pivot-lagflow.json"
    if not path.exists():
        pytest.skip("requires run")
    doc = json.loads(path.read_bytes())
    tables = view.tabulate(doc)
    assert tables == (view.ROOT / "PIVOT_LAGFLOW_TABLES.md").read_text()
    rows = view.pairs(doc)
    assert len(rows) == 4
    for way in view.WAYS:
        for target in ("row", "natural"):
            n = view.tally(rows, way, target, "", "moves")
            assert view.tally(rows, way, target, "undo", "moves") == 0
            if target == "row":
                assert view.tally(rows, way, target, "m15", "matched") == n
                assert view.tally(rows, way, target, "m15", "added") == 0
            for k in view.ROUTES:
                assert 0 <= view.tally(rows, way, target, k, "matched") <= n
    assert (
        len(
            {
                len(line.split("|"))
                for line in tables.splitlines()
                if line.startswith("| 61 자유")
            }
        )
        == 1
    )
