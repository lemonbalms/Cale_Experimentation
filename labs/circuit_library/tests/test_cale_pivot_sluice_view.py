"""The published appendix must not depend on any individual letter sequence."""

import json

import pytest

from experiments.cale import pivot_sluice_view as v


def test_numeric_columns_and_placeholder():
    assert len(v.columns("mask", "count")) == 2
    assert (v.p.ROOT / "pivot-sluice.html.in").read_text().count("__DATA__") == 1
    with pytest.raises(ValueError, match="design"):
        v.validate({"arms": []})


def test_public_table_and_private_view():
    report = v.p.ROOT / "pivot-sluice.json"
    if not report.is_file():
        pytest.skip("private report absent")
    doc = json.loads(report.read_bytes())
    text = v.tables(doc)
    assert text == (v.p.ROOT / "PIVOT_SLUICE_TABLES.md").read_text()
    assert v.render(doc) == (v.p.ROOT / "pivot-sluice.html").read_text()
    assert text.count("| mix31 |") == 3 and text.count("| native |") == 2
    assert all(t["letters"] not in text for c in doc["contexts"] for t in c["cases"])
    if any(c["cases"] for c in doc["contexts"]):
        next(t for c in doc["contexts"] for t in c["cases"])["letters"] = "<img/>"
        with pytest.raises(ValueError, match="case"):
            v.render(doc)
