"""Deterministic aggregate export and offline evidence comparison."""

import json

import pytest

from experiments.cale import pivot_last_reads_view as v


def test_read_layers():
    assert v.levels(63) == "전체" and v.levels(0) == "없음"
    assert v.levels(17) == "34·38" and v.levels(8) == "37"
    with pytest.raises(ValueError, match="layout"):
        v.validate({"arms": []})


def test_aggregate_export_and_case_shape():
    root = v.p.ROOT
    src = root / "pivot-last-reads.json"
    if not src.exists():
        pytest.skip("private runs")
    doc = json.loads(src.read_text())
    text = v.tables(doc)
    assert text == (root / "PIVOT_LAST_READS_TABLES.md").read_text()
    assert text.count("| m47 |") == 2 and text.count("| 1.m47 |") == 2
    assert text.count("| 1.native |") == 1
    assert all(
        row["letters"] not in text for c in doc["contexts"] for row in c["cases"]
    )
    assert all(
        name not in text
        for name in ("winners", "indices", "sources", "weights", "nativeHash")
    )
    html = v.render(doc)
    assert html == (root / "pivot-last-reads.html").read_text()
    assert "default-src 'none'" in html and "__DATA__" not in html
    assert "https://" not in html and "http://" not in html
    for group in doc["contexts"]:
        if group["cases"]:
            group["cases"][0]["winners"][0][0] = "</script>"
            with pytest.raises(ValueError, match="case"):
                v.render(doc)
            break
