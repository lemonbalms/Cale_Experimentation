"""Check before rendering and reject inaccurate offline comparisons."""

import json
from pathlib import Path
from runpy import run_path

import pytest

from experiments.cale import pivot_phrasing as p
from experiments.cale import pivot_phrasing_view as view


def test_reconcile_four_cells_and_two_lexical_contexts(monkeypatch):
    fixture = run_path(
        str(Path(__file__).with_name("test_cale_pivot_phrasing_report.py"))
    )
    doc = fixture["simulated_report"](monkeypatch)
    data = view.pack(doc)
    assert data["panels"][0]["overall"]["cells"] == 128
    group = doc["panels"][0]["questions"][0][0]["live"]
    for src, key, error in (
        (doc["rows"][0], "placement", "cells"),
        (group["gates"], "late", "gate"),
        (group["ci"]["total"], 1, "mean"),
        (doc["panels"][1]["edges"][0][1], "right", "edge orientation"),
        (doc["lexical"]["1.6"]["lead"], 0, "word directions"),
    ):
        old = src[key]
        src[key] = old + 1
        with pytest.raises(ValueError, match=error):
            view.pack(doc)
        src[key] = old


def test_inline_json_never_closes_script():
    html = view.render({"note": "</script><script>bad()"})
    assert html.count("</script>") == 1 and "\\u003c/script>" in html


def test_event_filter_separates_ties_recovery_and_new_losses():
    win = view.point([9, 8, 33, 34, 9, 8])
    tie = view.point([9, 9, 33, 34, 9, 9])
    miss = view.point([8, 9, 34, 33, 9, 8])
    assert tie["margin"] == 0 and not tie["won"] and miss["gap"] == -1
    scores = {"base": win, "swap": tie, "late": win, "assistant": miss, "flip": tie}
    assert view.category(scores) == ["swap", "pairOnly", "flip"]
    scores.update(late=tie, assistant=win, flip=win)
    assert view.category(scores) == ["swap", "only61"]
    scores.update(swap=win)
    assert view.category(scores) == ["newLoss"]
    scores.update(base=tie)
    assert not view.category(scores)


def test_winner_partition_counts_repeated_lists_and_ties_once_per_edit():
    rows = []
    for winner, margin, gap in [(32, 1, -1), (33, 2, 4), (58, 1, 3), (34, 0, 0)]:
        scores = {
            "base": {"runner": 33},
            "swap": {"won": False, "gap": gap, "margin": margin, "top": winner},
        }
        rows.append(
            {
                "text": "ABCDEF",
                "rival": "A",
                "stem": 1,
                "scores": scores,
                "groups": ["swap"],
            }
        )
    assert view.inventory(rows, "swap") == {
        "cases": 4,
        "stems": 1,
        "tie": 1,
        "rival": 1,
        "middle": 1,
        "outside": 1,
        "runner": 1,
        "ahead": 2,
    }


def test_local_page_uses_verified_measurements():
    path = p.ROOT / "pivot-phrasing.json"
    if not path.exists():
        pytest.skip("requires the private measurement report")
    data = view.measured(json.loads(path.read_bytes()))
    assert view.render(data) == path.with_suffix(".html").read_text()
