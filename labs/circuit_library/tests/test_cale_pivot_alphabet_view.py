"""Check aggregate identity and independent display of static and dynamic effects."""

import json

import pytest
from test_cale_pivot_alphabet_report import fixture

from experiments.cale import lab_plan
from experiments.cale import pivot_alphabet as p
from experiments.cale import pivot_alphabet_report as r
from experiments.cale import pivot_alphabet_view as view


def fake():
    y = fixture()
    summary, data = r.measure(y, True)
    cells = [
        (
            {
                "context": c,
                "eligible": True,
                "block": 1 + n // 8,
                "dose": {k: 0 for k in p.STATES},
                **{s: summary for s in p.READS},
            },
            {s: data for s in p.READS},
        )
        for c in range(3)
        for n in range(16)
    ]
    weights = r.core.draws(p)
    head = r.summarize(cells[:16], weights)
    doc = {
        "spec": p.spec(),
        "parent": {},
        "protocol": {"plan": lab_plan.digest(p.PLAN)},
        "tails": p.TAILS,
        "alphabet": {
            "plan": lab_plan.digest(p.PLAN),
            "edits": {
                k: {"hash": "f" * 64, "norm": 1, "scale": 1, "overlap": int(k == "cut")}
                for k in ("cut", *p.CONTROLS)
            },
            "residual": 0,
            "onlyError": 0,
            **{
                k: "0" * 64
                for k in ("letters", "source", "kept", "basis", "projection")
            },
        },
        "rows": [x for x, _ in cells],
        "summary": [head] * 3,
        "parentPass": [16] * 3,
    }
    parent = {
        "hashes": {},
        "spec": p.spec(),
        "summary": [{"live": {"7": {"verdict": {"value.confirmed": 16}}}}] * 3,
    }
    return doc, parent


def test_operator_chart_recomputes_condition_and_score_counts(monkeypatch):
    monkeypatch.setattr(p, "spec", dict)
    monkeypatch.setattr(p, "DRAWS", 8)
    doc, parent = fake()
    raw = view.render(view.pack(doc, parent))
    assert "__DATA__" not in raw and "25차원" in raw
    assert "f" * 64 not in raw
    doc["summary"][0]["fixed"]["events"]["only"]["native"]["wins"] -= 1
    with pytest.raises(ValueError, match="top one"):
        view.pack(doc, parent)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-alphabet.html").exists(), reason="private chart"
)
def test_offline_view_matches_the_original_documents():
    docs = [
        json.loads((p.ROOT / f"pivot-{name}.json").read_bytes())
        for name in ("alphabet", "newline")
    ]
    assert (p.ROOT / "pivot-alphabet.html").read_text() == view.render(view.pack(*docs))
