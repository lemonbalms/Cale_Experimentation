import json
import shutil
import subprocess

import pytest

from experiments.cale import pivot_routesplit_compare as v


def test_javascript_is_offline_and_parses_with_no_server():
    s = (v.ROOT / "pivot-routesplit-compare.html.in").read_text()
    assert s.count("__MEASURED__") == 1 and "https:" not in s and "fetch(" not in s
    js = s.split("<script>")[1].split("</script>")[0]
    if not shutil.which("node"):
        pytest.skip("needs Node")
    subprocess.run(["node", "--check"], input=js, text=True, check=True)


def test_measured_grid_with_all_weight_controls_and_stages():
    paths = [v.ROOT / f"pivot-{k}.json" for k in ("entrysplit", "routesplit")]
    if not all(p.is_file() for p in paths):
        pytest.skip("requires 806 and 811 summaries")
    a, b = [json.loads(p.read_text()) for p in paths]
    template = v.ROOT / "pivot-routesplit-compare.html.in"
    assert v.render(a, b, template.read_text()) == template.with_suffix("").read_text()
    moved, masks, languages = v.pack(a, b)
    assert moved == a["changes"] and masks["m31"][:4] == [
        moved[0],
        0,
        moved[0],
        moved[0],
    ]
    assert len(masks) == 41 and set(languages) == {"ko", "ko2", "en"}
    for k, (_, wins, count, pairs, rules, valid) in languages.items():
        assert wins >= count[0] and count[0] >= count[1] and len(pairs) == 16
        assert pairs[1][1] == b["results"][k]["behavior"]["restored"]["8"][0]
        assert all(len(q[1]) == 6 and len(q[2]) == 4 for q in rules.values())
