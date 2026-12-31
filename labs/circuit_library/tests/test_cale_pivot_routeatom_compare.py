import json
import shutil
import subprocess

import pytest

from experiments.cale import pivot_routeatom_compare as v

p = v.p


def test_self_contained_comparison():
    t = (p.ROOT / "pivot-routeatom-compare.html.in").read_text()
    assert "fetch(" not in t and "https:" not in t and "default-src 'none'" in t
    if not shutil.which("node"):
        pytest.skip("needs Node")
    subprocess.run(
        ["node", "--check"],
        input=t.split("<script>")[1].split("</script>")[0],
        text=True,
        check=True,
    )


def test_all_real_cells():
    f = p.ROOT / "pivot-routeatom.json"
    if not f.exists():
        pytest.skip("requires private 816 measurements")
    d = json.loads(f.read_bytes())
    assert (p.ROOT / "pivot-routeatom-compare.html").read_text() == v.render(d)
    for k, item in v.pack(d).items():
        q = d["results"][k]
        assert item["cases"][0][1:4] == q["predictions"]["second.mix"]["A"][1:]
        assert item["cuts"][2][:2] == ["2·3", q["lesions"]["cuts"]["p2"]["rescues"][0]]
        assert len({row[0] for row in item["cuts"]}) == 18
        assert item["events"][0] == sum(item["parts"])
        assert item["parts"][1::2] == [
            q["lesions"]["union"][key][0] for key in ("001", "011", "101", "111")
        ]
        assert len(item["slots"]) == 32 and item["routes"][0][1] == item["n"]
        assert sum(r[1] for r in item["routes"][1:]) == item["n"]
        assert len(item["cases"]) == 3


def test_text_tables_show_every_term():
    d = (p.ROOT / "PIVOT_ROUTEATOM_TABLES.md").read_text()
    assert d.count("\n| p2 |") == 3
    assert d.count("\n| 001 |") == 3
    tables = d.split("\n| 항 | 순위 | 교체 |")[1:]
    assert len(tables) == 3
    for section in tables:
        rows = section.split("\n\n", 1)[0].splitlines()[2:]
        assert len(rows) == 32
        for row, key in zip(rows, p.SLOTS, strict=True):
            term, rank = key.split(".")
            assert row.startswith(f"| {term} | {int(rank) + 1} |")
