from experiments.cale import pivot_timing_view as v


def test_rendered_choices_match_paired_first_step_scores():
    text = v.build()
    assert text == (v.p.ROOT / "pivot-timing.html").read_text()
    assert "http:" not in text and "https:" not in text and "@@DATA@@" not in text
