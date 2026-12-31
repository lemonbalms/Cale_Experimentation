"""The offline reader must conserve reversals and track case identities."""

import json

import pytest

from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_view as view


def test_templates_only_embed_serialized_data_and_escape_tags():
    text = view.render({"test": "</script>"})
    assert text.count("</script>") == 1
    assert "__DATA__" not in text and "https://" not in text


def test_displayed_intersection_uses_original_pair_ids():
    match = {"strict": [True, False]}
    swap = {"strict": [False, True]}
    names = p.DIRECT + p.PATHS[2:]
    cases = [
        {
            "letters": "ABCDEF",
            "indices": [0, 0, 1, 0],
            "target": "F",
            "arms": {
                k: swap if k == "late" or k.endswith(".only") else match for k in names
            },
        }
    ]
    stats = {
        "arms": {
            k: {
                "asymmetric": 1,
                "won": 1,
                "lost": 0,
                "gained": 0,
                "reverse": int(cases[0]["arms"][k] == swap),
            }
            for k in names
        },
        "cuts": {k: {"both": 1} for k in p.CUTS},
    }
    report = {
        "contexts": [{"context": j, "main": stats, "examples": cases} for j in range(2)]
    }
    companion = {
        "contexts": [
            {"cases": [{"indices": [0, 0, 1, 0], "gap": dict.fromkeys(p.PATHS)}]}
        ]
        * 2
    }
    assert len(view.prepare(report, companion)["groups"]) == 2
    stats["cuts"]["last34"]["both"] = 0
    with pytest.raises(ValueError, match="intersection"):
        view.prepare(report, companion)
    companion["contexts"][0]["cases"][0]["indices"][0] = 1
    with pytest.raises(ValueError, match="rival order"):
        view.prepare(report, companion)


def test_private_report_is_linked_to_fixed_competitors():
    path = p.ROOT / "pivot-neighbor-rivals.json"
    if not path.exists():
        pytest.skip("private report not present")
    raw = (p.ROOT / "pivot-neighbor.json").read_bytes()
    companion = json.loads(path.read_bytes())
    assert companion["source"] == view.verify.old.sha(raw)
    view.prepare(json.loads(raw), companion)
