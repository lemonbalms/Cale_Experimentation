"""Verify trace provenance and unambiguous rendering, including ties."""

import json
from html.parser import HTMLParser

import pytest

from experiments.cale import pivot_graft_view as view


def test_all_four_report_sections_are_outside_the_three_column_summary():
    sections = []

    class Layout(HTMLParser):
        depth = 0

        def handle_starttag(self, tag, attrs):
            if tag == "div":
                self.depth += 1
            if tag == "section":
                sections.append(self.depth)

        def handle_endtag(self, tag):
            if tag == "div":
                self.depth -= 1

    Layout().feed(view.render({}))
    assert sections == [0, 0, 0, 0]


def test_letter_gap_and_tied_leader_have_different_meanings():
    assert view.point([6, 1, 40, 48, 6, 6], [-1, 2]) == [5, -3, 40, 48, 0, 0]
    assert view.point([6, 1, 40, 48, 6, 5], [-1, 2]) == [5, -3, 40, 48, 1, 1]
    assert "</script><h1>" not in view.render({"name": "</script><h1>"})


@pytest.mark.skipif(
    not (view.p.ROOT / "pivot-graft.html").exists(), reason="private report"
)
def test_offline_chart_matches_every_measured_score_and_rejects_changed_inputs():
    doc = json.loads((view.p.ROOT / "pivot-graft.json").read_bytes())
    jobs, meta = view.verify.load()
    assert all(doc[k] == v for k, v in meta.items())
    assert (
        view.render(view.pack(jobs, doc))
        == (view.p.ROOT / "pivot-graft.html").read_text()
    )
    jobs[0][0]["novel"]["live"]["cut"][0][0] += 1
    with pytest.raises(ValueError, match="individual gaps"):
        view.pack(jobs, doc)
