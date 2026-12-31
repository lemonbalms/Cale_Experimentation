"""Refuse mismatched row identities even when no private traces are available."""

import json

import pytest

from experiments.cale import pivot_chicory as p
from experiments.cale import pivot_chicory_view as view


def test_swapping_question_indices_invalidates_view():
    with pytest.raises(ValueError, match="alignment"):
        view.payload(
            {
                "spec": p.spec(),
                "rows": [{"row": 1, "placement": 0, "block": 1, "context": 0}] * 48,
            }
        )


@pytest.mark.skipif(
    not (p.ROOT / "pivot-chicory.html").exists(), reason="local measurements only"
)
def test_data_matches_native_counts_and_omits_individual_scores():
    page = (p.ROOT / "pivot-chicory.html").read_text()
    assert view.render() == page
    data = json.loads(page.split("const data=", 1)[1].split(";\n", 1)[0])
    report = json.loads((p.ROOT / "pivot-chicory.json").read_bytes())
    assert len(data["cells"]) == 48
    for cell, row in zip(data["cells"], report["rows"], strict=True):
        for read in p.READS:
            for k, (a, b) in p.PAIR.items():
                effect, neg, pos, wins, ref = cell[read]["changes"][k]
                d = row[read]["native"]["contrasts"][k]
                assert (effect, neg, pos) == (
                    d["mean"],
                    d["negative"]["passed"],
                    d["positive"]["passed"],
                )
                assert (wins, ref) == tuple(
                    row[read]["events"][x]["wins"] for x in (a, b)
                )
    assert all(
        x not in page
        for x in ("fp64", "__DATA__", "<script src", "https://", "safetensors")
    )
