"""The reader embeds aggregates and displays every prespecified condition."""

import json
import re

import pytest

from experiments.cale import pivot_lettergate_view as v


def test_reader_has_no_network_or_input_level_data():
    page = (v.ROOT / "pivot-lettergate.html.in").read_text()
    assert page.count("@@DATA@@") == 1
    assert "default-src 'none'" in page
    assert all(
        s not in page
        for s in ("fetch(", "http:", "https:", "<iframe", "localStorage", "nativeHash")
    )
    assert "</script>" not in v.wire(["</script>"])


def test_reader_reproduces_all_panels_and_does_not_embed_trajectories():
    path = v.ROOT / "pivot-lettergate.html"
    if not path.exists():
        pytest.skip("render the completed measurements first")
    tables, page = v.render()
    assert page == path.read_text()
    for name, md in tables.items():
        assert (v.ROOT / name).read_text() == md
    payload = re.search(
        r'<script id="data" type="application/json">(.*?)</script>', page
    )[1]
    assert all(
        s not in payload
        for s in ("hash", "source", "nativeHash", "context", "tokens", "ids", "shards")
    )
    a, b, c = json.loads(payload)
    assert [len(z) for z in (a, b, c)] == [10, 4, 10]
    assert sum(len(row["items"]) for group in (a, b, c) for row in group) == 1036
    assert all(len(row["drops"]) == 4 for row in c)
    for row in b:
        assert {tuple(x[:2]) for x in row["items"]} == set(v.scan.ROUTES)
    for row in a + c:
        for x in row["items"]:
            assert x[1] == row["items"][0][1] + x[2] - x[3]
            assert x[6] <= x[5] <= x[3] and x[4] <= 192 - x[1]
    for row in c:
        assert [int(x[0]) for x in row["items"]] == list(range(64))
