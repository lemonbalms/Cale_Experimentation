"""Recompute all matched contrasts and check identically intervened paths."""

import json

import pytest
from test_cale_pivot_thyme_audit import verify

from experiments.cale import pivot_basil as p
from experiments.cale import pivot_basil_report as report


@pytest.mark.skipif(
    not (p.ROOT / "pivot-basil.json").exists()
    and not any((p.ROOT / "pivot-549").glob("basil-*.json")),
    reason="requires measured outcomes",
)
def test_distractor_interventions_against_unsorted_outputs():
    verify(p, "basil", 549)
    for j in range(3):
        raw = json.loads((p.ROOT / f"pivot-549/basil-{j}.json").read_bytes())
        assert raw["tokens"] == report.TOKENS[j]
        for row in raw["rows"]:
            g = row["controls"]
            if "all.31a" not in g:
                continue
            for s in ("31a", "34m", "36a"):
                assert g["all." + s] == g["early." + s] == g["cut." + s]
            assert g["31a.31a"] == g["all.31a"]
            assert g["a.38a"] == g["am.38a"]
            # Fixing both layer-38 writes is the only difference within each comparison.
            assert "cut.38a" not in g and "cut.38m" not in g
