"""Check aggregate-only tables and the distinction between signs and winners."""

import json

import pytest

from experiments.cale import pivot_funnel_tables as t


def test_fixed_duel_can_agree_while_a_third_token_wins():
    obj = {
        "exact": True,
        "nativeGap": {"source": [1, -1], "sum39": [1, -2], "arithmetic": [0, -1]},
        "highGap": {"sum39": [-1, -1], "arithmetic": [0.01, -1]},
        "winners": {"source": [32, 45], "sum39": [32, 50]},
        "ties": {"sum39": [False, False]},
    }
    items = [obj, {"exact": False}]
    assert t.concordance(items, "sum39") == [1, 1, 0, 0]
    assert t.concordance(items, "arithmetic") == [1, 0, 1, "—"]
    obj["winners"]["sum39"] = [32, 45]
    assert t.concordance(items, "sum39")[-1] == 1
    obj["ties"]["sum39"][1] = True
    assert t.concordance(items, "sum39")[-1] == 0


def test_table_rejects_strings_and_inconsistent_counts():
    native = {"won": 1, "asymmetric": 1}
    d = {
        "won": 1,
        "gained": 1,
        "lost": 1,
        "ties": 0,
        "oneChange": 0,
        "reverse": 1,
        "exact": 0,
    }
    assert t.event(d, native)[-2:] == ["—", "—"]
    with pytest.raises(ValueError, match="counts"):
        t.event(dict(d, ties="text"), native)
    with pytest.raises(ValueError, match="balance"):
        t.event(dict(d, oneChange=1), native)


def test_published_counts_recomputed():
    report = t.p.ROOT / "pivot-funnel.json"
    path = t.p.ROOT / "PIVOT_FUNNEL_TABLES.md"
    if not report.is_file() or not path.is_file():
        pytest.skip("requires local results")
    doc = json.loads(report.read_bytes())
    text = t.render(doc)
    assert text == path.read_text()
    assert not any(c["letters"] in text for g in doc["contexts"] for c in g["cases"])
    assert text.count("| late.source |") == text.count("| markers.source |") == 2
    assert len([s for s in text.splitlines() if s.startswith("| ")]) == 329
