"""A broken count, causal gate or displayed arm must fail the reader."""

import json
from copy import deepcopy

import pytest

from experiments.cale import pivot_transit as p
from experiments.cale import pivot_transit_view as v


def fixture():
    values = {k: {"value": 0.5, "interval": [0.3, 0.7]} for k in p.ARMS}
    counts = {
        k: {
            "won": 3030,
            "lost": 0,
            "gained": 0,
            "asymmetric": 42,
            "reverse": 0,
            "shared": 0,
            "both": 0,
        }
        for k in p.ARMS
    }
    summary = {
        "tests": {k: {"pass": True} for k in p.TESTS},
        "serial": True,
        "dominant": True,
        "values": values,
    }
    ctx = {
        "eligible": True,
        "decisions": counts,
        "near": summary,
        "far": deepcopy(summary),
    }
    return {
        "verdict": {"serial": True, "dominant": True},
        "contexts": [ctx, deepcopy(ctx)],
        "arms": list(p.ARMS),
    }


def test_two_backgrounds_and_two_comparators_are_all_required():
    d = fixture()
    assert "__DATA__" not in v.render(d)
    d["contexts"][1]["near"]["tests"]["overFull"]["pass"] = False
    with pytest.raises(ValueError, match="gates"):
        v.compact(d)
    d["contexts"][1]["near"]["dominant"] = False
    with pytest.raises(ValueError, match="contexts"):
        v.compact(d)
    d["verdict"]["dominant"] = False
    assert v.compact(d)["verdict"] == {"serial": True, "dominant": False}


def test_decision_conservation_and_missing_arms():
    d = fixture()
    d["contexts"][0]["decisions"]["late"]["lost"] = 3
    with pytest.raises(ValueError, match="balance"):
        v.compact(d)
    d = fixture()
    d["contexts"][1]["far"]["values"].pop("early0.37.only")
    with pytest.raises(ValueError, match="coverage"):
        v.compact(d)


def test_private_summary_is_valid():
    path = p.ROOT / "pivot-transit.json"
    if not path.exists():
        pytest.skip("private scores absent")
    v.render(json.loads(path.read_bytes()))
