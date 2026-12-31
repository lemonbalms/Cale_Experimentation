import json

import pytest

from experiments.cale import pivot_readsplit_view as view


def test_no_partial_replacement():
    with pytest.raises(ValueError):
        view.render({"parts": []}, {"rows": []}, "__RESULTS__ __RESULTS__")


def test_tables_and_local_data():
    if not (view.ROOT / "pivot-readsplit.html").exists():
        pytest.skip("render both studies first")
    a, b = [
        json.loads((view.ROOT / f"pivot-{key}.json").read_bytes())
        for key in ("lagtap", "readsplit")
    ]
    page = (view.ROOT / "pivot-readsplit.html").read_text()
    assert page == view.render(
        a, b, (view.ROOT / "pivot-readsplit.html.in").read_text()
    )
    one, two = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])[0]
    assert sum(len(t[2]) for t in one + two) == 540
    assert len(one) == 4 and len(two) == 10
    for rows in (one, two):
        for _, _, arms in rows:
            assert len({x[0] for x in arms}) == len(arms)
    for (_, _, cases), (_, _, row) in zip(one, view.lagrows(a), strict=True):
        for k, d, e, t, u, matched, extra, lost, ties, intact in cases:
            assert [d, e, t, u] == [
                row["metrics"][m]["scores"][kind][k]["value"]
                for kind in ("D", "T")
                for m in ("near", "far")
            ]
            assert matched == row["cuts"][k]["matched"]
            assert extra == row["cuts"][k]["added"]
            assert lost == row["damage"][k]["lost"]
            assert ties == row["cuts"][k]["ties"]
            assert intact == row["damage"][k]["intact"]
    for (_, n, cases), z in zip(two, b["rows"], strict=True):
        assert n == z["choices"]["m63"]["lostA"]
        assert len(cases) == 48
        assert cases[14][0] == "m49" and cases[14][3] == z["choices"]["m49"]["matchedA"]
        assert cases[4][3] == z["sites"]["last0"]["contrast"]["lostA"]
        assert cases[8][3] == z["sites"]["prefix0"]["contrast"]["lostA"]
    assert view.readout(b) == (view.ROOT / "PIVOT_READSPLIT_TABLES.md").read_text()
    assert view.lags(a) == (view.ROOT / "PIVOT_LAGTAP_TABLES.md").read_text()
