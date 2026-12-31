import json

from experiments.cale import pivot_writebridge_view as v


def test_archive_matches_all_switches():
    source = v.p.ROOT / "pivot-writebridge.json"
    path = v.p.ROOT / "PIVOT_WRITEBRIDGE_TABLES.md"
    if source.is_file():
        doc = json.loads(source.read_bytes())
        assert path.read_text() == v.tabulate(doc)
        assert v.choice_totals(doc)["m31"][-2:] == [doc["changes"][0], 0]
    body = path.read_text()
    for k in v.p.MODES:
        assert body.count(f"\n| {k} |") == 1
    assert "nan" not in body.lower()
