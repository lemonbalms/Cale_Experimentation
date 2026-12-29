from experiments.cale import pivot_route_view as view


def test_offline_route_rebuilds_from_verified_study_outputs():
    html = view.build()
    assert html == (view.route.ROOT / "pivot-route.html").read_text()
    assert "@@DATA@@" not in html
    assert "https:" not in html and "http:" not in html and "fetch(" not in html
