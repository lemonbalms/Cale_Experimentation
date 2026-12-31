import json
import shutil
import subprocess

import pytest

from experiments.cale import pivot_arrival_view as view

p = view.p


def test_all_labels_are_reachable_without_network():
    source = (p.ROOT / "pivot-arrival-compare.html.in").read_text()
    assert (
        "default-src 'none'" in source
        and "https:" not in source
        and "fetch(" not in source
    )
    assert set(view.ORDER) == set(p.MODES) and len(view.ORDER) == 27
    assert len({view.label(k) for k in p.PARTS}) == 16
    if not shutil.which("node"):
        pytest.skip("requires Node")
    subprocess.run(
        ["node", "--check"],
        input=source.split("<script>")[1].split("</script>")[0],
        text=True,
        check=True,
    )


def test_public_table_and_private_view_match_real_counts():
    src = p.ROOT / "pivot-arrival.json"
    if not src.exists():
        pytest.skip("requires private scores")
    d = json.loads(src.read_bytes())
    md = view.tabulate(d)
    assert (p.ROOT / "PIVOT_ARRIVAL_TABLES.md").read_text() == md
    assert (p.ROOT / "pivot-arrival-compare.html").read_text() == view.render(d)
    assert "__SUMMARY__" not in view.render(d)
    assert "sources" not in json.dumps(view.pack(d))
    for k in view.ORDER:
        n, hit, added, tie, other, te, stable, diff = view.totals(d, k)
        assert hit + tie + other == n == d["moves"][0]
        assert te + stable == added
        assert diff >= tie + other + added
        assert md.split("## 점수 회복")[0].count("| " + k + " |") == 1
    for k in view.r.EDGES:
        assert (
            md.split("## 사전 비교")[1]
            .split("## 조건별 선택")[0]
            .count("| " + k + " |")
            == 1
        )
    assert view.totals(d, "m31")[-1] == 0
