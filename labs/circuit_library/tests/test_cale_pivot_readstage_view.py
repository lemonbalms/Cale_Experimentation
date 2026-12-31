import json

from experiments.cale import pivot_readstage_view as v


def test_every_estimator_and_stage():
    path = v.p.ROOT / "PIVOT_READSTAGE_TABLES.md"
    raw = v.p.ROOT / "pivot-readstage.json"
    if raw.is_file():
        doc = json.loads(raw.read_bytes())
        assert v.tabulate(doc) == path.read_text()
        for d in doc["results"].values():
            assert d["choices"]["total"] == 2304
    body = path.read_text()
    for key in v.RULE.values():
        for label in v.SITE.values():
            assert body.count(f"\n| {key} | {label} |") == 3
    assert "nan" not in body.lower()
