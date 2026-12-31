"""Check that the offline export reflects every condition and contains no raw traces."""

import json

import pytest

from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_view as v


def test_reader_rejects_missing_cells(monkeypatch):
    monkeypatch.setattr(p, "spec", dict)
    with pytest.raises(ValueError, match="design"):
        v.payload({"spec": {}, "rows": [], "summary": [{}, {}, {}]})
    with pytest.raises(ValueError, match="panel"):
        v.panel([], {})


@pytest.mark.skipif(
    not (p.ROOT / "pivot-strait.html").exists(), reason="private outputs"
)
def test_view_excludes_raw_arms_and_rejects_misleading_totals():
    doc = json.loads((p.ROOT / "pivot-strait.json").read_bytes())
    text = (p.ROOT / "pivot-strait.html").read_text()
    assert v.render() == text
    assert not any(
        k in text
        for k in (
            "__DATA__",
            "https://",
            "<script src",
            "hashes",
            "safetensors",
            "projection",
            "h7q1g0-",
        )
    )
    doc["summary"][0]["live"]["7"]["flips"]["flip"] += 1
    with pytest.raises(ValueError, match="condition count"):
        v.payload(doc)
    doc["summary"][0]["live"]["7"]["flips"]["flip"] -= 1
    doc["rows"][2]["live"]["6"]["means"]["map.ends.ends"] += 1
    with pytest.raises(ValueError, match="effect mean"):
        v.payload(doc)
    doc["rows"][0]["block"] = 2
    with pytest.raises(ValueError, match="condition order"):
        v.payload(doc)
