"""Guard against mislabelled rankings, cells and aggregates in the public reader."""

import json

import pytest

from experiments.cale import pivot_tributary as p
from experiments.cale import pivot_tributary_view as view


def order():
    d = {
        "order": list(range(16)),
        "floor": [1.0] + [0.0] * 15,
        "groups": {"1": [[0], [1]], "4": [list(range(4)), list(range(4, 8))]},
    }
    d["score"] = [d["floor"].copy() for _ in range(4)]
    return d


def test_rank_checks_all_discovery_panels_and_comparators():
    d = order()
    assert view.ranking(d)[0] == {"head": 0, "floor": 1.0}
    d["score"][3][0] = 0.5
    with pytest.raises(ValueError, match="ranking"):
        view.ranking(d)
    d = order()
    d["groups"]["1"][1] = [0]
    with pytest.raises(ValueError, match="ranking"):
        view.ranking(d)


def test_view_rejects_reordered_questions(monkeypatch):
    monkeypatch.setattr(p, "spec", dict)
    wrong = {"row": 1, "placement": 0, "block": 1, "context": 0}
    with pytest.raises(ValueError, match="label mismatch"):
        view.payload(
            {
                "selection": {**order(), "spec": {}},
                "rows": [wrong] * 96,
                "summary": [{}] * 3,
            }
        )


@pytest.mark.skipif(
    not (p.ROOT / "pivot-tributary.html").exists(), reason="private output"
)
def test_view_matches_all_native_results_and_excludes_scores():
    html = (p.ROOT / "pivot-tributary.html").read_text()
    assert html == view.render()
    assert all(
        x not in html
        for x in (
            "safetensors",
            "diagnostic",
            "__DATA__",
            "<script src",
            "https://",
            "projection",
            "hashes",
            "packs",
        )
    )
    source = json.loads((p.ROOT / "pivot-tributary.json").read_bytes())
    data = view.payload(source)
    for c, r in zip(data["cells"], source["rows"], strict=True):
        for read in p.READS:
            for k, v in c[read]["effects"].items():
                assert v["mean"] == r[read]["contrasts"][k]["mean"]
                assert (
                    v["peer"] == r[read]["contrasts"][k]["peer"]["negative"]["passed"]
                )
    source["summary"][1]["all"]["ci"]["live.1put"][1] += 1
    with pytest.raises(ValueError, match="mean"):
        view.payload(source)
