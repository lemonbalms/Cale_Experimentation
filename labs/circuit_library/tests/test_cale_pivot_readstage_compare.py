import json
import shutil
import subprocess

import pytest

from experiments.cale import pivot_readstage_compare as v


def test_offline_script_is_complete():
    template = (v.ROOT / "pivot-readstage-compare.html.in").read_text()
    assert template.count("__REPORT__") == 1 and "http" not in template
    with pytest.raises(ValueError):
        v.render({}, {}, template + template)
    if shutil.which("node"):
        subprocess.run(
            ["node", "--check", "-"],
            text=True,
            input=template.split("<script>")[1].split("</script>")[0],
            check=True,
        )


def test_each_explorer_row_matches_reported_comparisons():
    paths = [v.ROOT / f"pivot-{k}.json" for k in ("writebridge", "readstage")]
    if not all(f.exists() for f in paths):
        pytest.skip("requires both reports")
    a, b = (json.loads(f.read_bytes()) for f in paths)
    template = (v.ROOT / "pivot-readstage-compare.html.in").read_text()
    html = v.render(a, b, template)
    assert "__REPORT__" not in html and "http" not in html
    assert html == (v.ROOT / "pivot-readstage-compare.html").read_text()
    flows, reads = v.compact(a, b)
    assert len(flows) == 8 and len(reads) == 15
    for i, (_, n, grid, rot) in enumerate(flows):
        assert len(grid) == 32 and len(rot) == 3
        assert grid[31][:2] == [[1, 1], [1, 1]] and grid[31][2:4] == [n, 0]
        assert grid[0][2] == 0 and grid[0][0] == [0, -3]
        row = a["parts"][i // 4][("n", "f")[i // 2 % 2]]
        for k, z in enumerate(grid):
            way = ("forward", "reverse")[i % 2]
            q = row["choices"]["rows"][way][f"m{k}"]
            assert z[2:5] == [q[label][0] for label in ("matched", "added", "ties")]
    for _, _, n, count, sites in reads:
        assert len(sites) == 7
        for i, (
            _,
            hits,
            extra,
            missed,
            mae,
            hidden,
            wrong,
            low,
            high,
            passed,
        ) in enumerate(sites):
            assert hits + missed == count and extra <= n - count and mae >= 0
            assert low <= high <= 1 and 0 <= passed <= 6
            assert (hidden is None) == (wrong is None) == (i == 6)
