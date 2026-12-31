"""Only aggregate measurements, consistent index tags and totals in the reader."""

import json

import pytest

from experiments.cale import pivot_estuary as p
from experiments.cale import pivot_estuary_view as view


def test_reject_misordered_rows(monkeypatch):
    monkeypatch.setattr(p, "spec", dict)
    bad = {"row": 7, "placement": 0, "block": 1, "context": 0}
    empty = {"ci": {}, "eligible": {}}
    panel = {
        "wins": 0,
        "verdict": {},
        "counts": {},
        "recovery": {},
        "events": {k: {"wins": 0} for k in view.report.NATIVE_NAMES},
    }
    empty.update(live=panel, fixed=panel)
    with pytest.raises(ValueError, match="cell order"):
        view.payload(
            {
                "spec": {},
                "rows": [bad] * 48,
                "originals": [{}] * 112,
                "summary": [empty] * 3,
            }
        )


@pytest.mark.skipif(
    not (p.ROOT / "pivot-estuary.html").exists(), reason="private outputs"
)
def test_view_omits_raw_inputs_and_matches_both_modes():
    html = (p.ROOT / "pivot-estuary.html").read_text()
    assert view.render() == html
    assert not any(
        t in html
        for t in (
            "https://",
            "<script src",
            "hashes",
            "safetensors",
            "__DATA__",
            "projection",
            "selectedRows",
        )
    )
    doc = json.loads((p.ROOT / "pivot-estuary.json").read_bytes())
    panels = view.payload(doc)
    for c, panel in enumerate(panels):
        assert len(panel["cells"]) == 16
        for j, cell in enumerate(panel["cells"]):
            n = (j // 8) * 24 + c * 8 + j % 8
            assert cell["sources"][0]["code"] == cell["code"]
            assert cell["sources"][2]["code"] == p.CODES[c][1 - j % 2]
            for read in p.READS:
                assert cell[read]["means"] == doc["rows"][n][read]["means"]
    doc["summary"][0]["ci"]["live.same"][1] += 1
    with pytest.raises(ValueError, match="aggregate"):
        view.payload(doc)
