"""Reject a bad corner sum or an incorrect pairing in the offline viewer."""

import json

import pytest

from experiments.cale import pivot_fjord as p
from experiments.cale import pivot_fjord_view as view


def test_invalid_design_rejected():
    with pytest.raises(ValueError, match="design"):
        view.payload({"spec": {}, "rows": [], "summary": []})


@pytest.mark.skipif(
    not (p.ROOT / "pivot-fjord.html").exists(), reason="private outputs"
)
def test_view_decomposition_and_rows_are_consistent():
    path = p.ROOT / "pivot-fjord.json"
    doc = json.loads(path.read_bytes())
    html = (p.ROOT / "pivot-fjord.html").read_text()
    assert html == view.render()
    assert not any(
        t in html
        for t in (
            "https://",
            "<script src",
            "hashes",
            "safetensors",
            "__DATA__",
            "projection",
            "packs",
        )
    )
    assert len(view.payload(doc)) == 3
    doc["summary"][1]["ci"]["live.7V"][1] += 1
    with pytest.raises(ValueError, match="decomposition"):
        view.payload(doc)
    doc = json.loads(path.read_bytes())
    doc["rows"][11]["placement"] = 0
    with pytest.raises(ValueError, match="cell order"):
        view.payload(doc)
