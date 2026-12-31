"""Ensure the offline page only displays the aggregate and selected cases."""

import json

import pytest

from experiments.cale import pivot_crossroads as p
from experiments.cale import pivot_crossroads_view as v


def mock():
    events = {
        k: {
            "won": 2500,
            "lost": 0,
            "gained": 0,
            "ties": 0,
            "reverse": 0,
            "shared": 0,
            "asymmetric": 1,
        }
        for k in p.ARMS
    }
    metric = {
        "passed": [],
        "failed": {"serial": ["source"]},
        "tests": {str(i): False for i in range(136)},
        "values": {
            k: {"value": 0, "loss": 0, "interval": [0, 0], "lossInterval": [0, 0]}
            for k in p.ARMS
        },
    }
    ctx = {
        "eligible": True,
        "decisions": events,
        "near": metric,
        "far": metric,
        "rival": metric,
        "rivalTies": 0,
        "cases": [],
    }
    return {"arms": list(p.ARMS), "contexts": [ctx, ctx], "passed": [], "count": 544}


def test_empty_cases_and_corrupt_balance():
    d = mock()
    assert "__DATA__" not in v.render(d)
    d["contexts"][0]["decisions"]["late.all"]["lost"] = 1
    with pytest.raises(ValueError, match="balance"):
        v.render(d)


def test_untrusted_labels_are_rejected():
    d = mock()
    d["contexts"][0]["cases"].append({"letters": "<img/>"})
    with pytest.raises(ValueError, match="example"):
        v.render(d)


def test_render_has_same_bytes_as_export():
    dest = p.ROOT / "pivot-crossroads.html"
    if not dest.is_file():
        pytest.skip("private page absent")
    assert dest.read_text() == v.render(
        json.loads((p.ROOT / "pivot-crossroads.json").read_bytes())
    )
