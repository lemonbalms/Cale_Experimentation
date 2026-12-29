from experiments.cale import pivot_branches_view as v


def test_published_view_matches_all_verified_panels():
    html = v.build()
    assert html == (v.branch.ROOT / "pivot-branches.html").read_text()
    assert "@@DATA@@" not in html and "<script src=" not in html
    assert "https://" not in html and "http://" not in html
