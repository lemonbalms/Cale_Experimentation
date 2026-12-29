"""Independent raw win and paired-rank checks on every background and key order."""

import json
from itertools import permutations

import pytest

from experiments.cale import keypath_figure as fig

p = fig.p


def test_every_condition_contrast_and_gate_replays():
    q = fig.report.main(p.ROOT)
    page = fig.render(p.ROOT, q)
    assert page == (p.ROOT / "keypath.html").read_text()
    rows = json.loads(
        page.split('id="data" type="application/json">')[1].split("</script>")[0]
    )
    assert rows["audit"] == q
    for name, g in q["groups"].items():
        assert len(g["tests"]) == 113 and len(g["counts"]) == 132
        for tag, stat in g["tests"].items():
            assert len(stat["lower"]) == (2 if tag.endswith(".margin") else 1)
            assert len(stat["panels"]) == 4
            assert stat["pass"] == (
                min(stat["lower"] + stat["panels"]) > stat["threshold"]
            )
        assert len(rows["panels"][name]) == 96
    for tag, test in q["verdict"].items():
        assert test == all(v["verdict"][tag] for v in q["groups"].values())


def win(z, i):
    return z[i] == max(z) and z.count(max(z)) == 1


def diff(z, i):
    return z[i] - max(z[:i] + z[i + 1 :])


@pytest.mark.parametrize("group", ["242", "243"])
@pytest.mark.parametrize("mode", ["pass", "cut"])
def test_every_raw_order_and_each_comparison_within_lists(group, mode):
    audit = p.preflight.read(p.ROOT / "keypath-report.json")["groups"][group]
    assigned = [[0.0, 0.0] for _ in range(3)]
    contrast = {i: [0.0, 0.0] for i in (25, 30, 35, 39)}
    for s in p.COHORTS[group]:
        for j in range(3):
            raw = p.preflight.read(p.ROOT / p.SEEDS[s] / f"edit-{j}.json")
            for n, r in zip(raw["blocks"], raw["results"], strict=True):
                pair = ["AB", "AC", "AD", "BC", "BD", "CD"][n % 6]
                first, second = map("ABCD".index, pair)
                y = second if mode == "pass" else first
                z = r["scores"]
                for order in permutations(range(3)):
                    chars = list("vvv")
                    prev = z[mode + ".read.vvv"]
                    for i in order:
                        chars[i] = "b"
                        now = z[mode + ".read." + "".join(chars)]
                        assigned[i][0] += win(now, y) - win(prev, y)
                        assigned[i][1] += diff(now, y) - diff(prev, y)
                        prev = now
                for state in ("00", "01", "10", "11"):
                    pre = mode + "." + state + "."
                    for site, totals in contrast.items():
                        hi, lo = z[pre + str(site)], z[pre + "base"]
                        if mode == "cut":
                            hi, lo = lo, hi
                        totals[0] += win(hi, second) - win(lo, second)
                        totals[1] += diff(hi, second) - diff(lo, second)
    effects = audit["effects"][mode]
    for layer, (count, gap) in zip(("27", "31", "35"), assigned, strict=True):
        summary = effects["keys"][layer]["average"]
        assert summary["net"] == pytest.approx(count / 6, abs=1e-7)
        assert summary["margin"] == pytest.approx(gap / (6 * 96), abs=1e-7)
    for i, (count, gap) in contrast.items():
        v = effects["route"][str(i)]
        assert v["net"] == count / 4
        assert v["margin"] == pytest.approx(gap / (4 * 96), abs=1e-7)
