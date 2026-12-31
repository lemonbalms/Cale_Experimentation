import json

import pytest

from experiments.cale import pivot_readbasis_view as view


def test_recreate_three_independent_summary_blocks():
    f = view.ROOT / "pivot-readbasis.json"
    if not f.exists():
        pytest.skip("requires run")
    doc = json.loads(f.read_bytes())
    text = view.tabulate(doc)
    assert text == (view.ROOT / "PIVOT_READBASIS_TABLES.md").read_text()
    for lang, i in view.GROUPS:
        r = doc["rows"][i : i + 3]
        assert all(t["task"] == lang for t in r)
        n = sum(t["choices"]["m63"]["lostA"] for t in r)
        assert doc["joint"][lang]["choices"]["aLoss"] == n
        assert text.count(view.GROUP_LABELS[lang]) == 1
    assert text.count("2–3 |") >= 3
