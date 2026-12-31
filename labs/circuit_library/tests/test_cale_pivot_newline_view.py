"""Render independently from the sealed aggregate, never from individual responses."""

import json

import pytest
from test_cale_pivot_newline_synthetic import worker

from experiments.cale import pivot_newline as p
from experiments.cale import pivot_newline_report as report
from experiments.cale import pivot_newline_view as view


def fake():
    jobs = [worker(i) for i in range(3)]
    # Known identical answers. Reuse one calculation across 48 metadata conditions.
    original, data = report.cell(jobs, 0, 0)
    rows = []
    for i in range(p.CELLS):
        b, c, w, q = p.indices(i)
        for z in (0, 1):
            row = dict(
                original,
                row=i,
                block=b + 1,
                context=c,
                word=p.LABELS[w],
                cue=("first", "last")[q],
                placement=z,
                code=p.CODES[c][z],
            )
            rows.append((row, data))
    return report.assemble({"spec": p.spec()}, rows)


def test_payload_includes_only_summaries_and_rejects_forged_totals(monkeypatch):
    monkeypatch.setattr(p, "spec", lambda: {"fake": 1})
    monkeypatch.setattr(p, "DRAWS", 8)
    doc = fake()
    result = view.payload(doc)
    assert len(result) == 3
    raw = view.render(result)
    assert "__DATA__" not in raw and "h7q1g0" not in raw
    assert "</script><img" not in view.render(["</script><img"])
    slot = doc["summary"][0]["live"]["7"]
    slot["verdict"]["value.confirmed"] -= 1
    with pytest.raises(ValueError, match="gates"):
        view.payload(doc)
    slot["verdict"]["value.confirmed"] += 1
    slot["recovery"]["both.late"]["back"] += 1
    with pytest.raises(ValueError, match="recovery"):
        view.payload(doc)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-newline.html").exists(), reason="private render"
)
def test_page_is_exactly_the_bound_summary():
    report = json.loads((p.ROOT / "pivot-newline.json").read_bytes())
    assert (p.ROOT / "pivot-newline.html").read_text() == view.render(
        view.payload(report)
    )
