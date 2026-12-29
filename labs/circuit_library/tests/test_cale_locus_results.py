"""Independently count unique wins, including ties, losses and sign reversals."""

from experiments.cale import locus_figure as figure
from experiments.cale import locus_plan as p
from experiments.cale import locus_report as report


def wins(z, target):
    return z[target] == max(z) and z.count(z[target]) == 1


def test_regenerate_and_recount_all_endpoints():
    result = report.main(p.ROOT)
    assert result == p.preflight.read(p.ROOT / "locus-report.json")
    assert figure.render(p.ROOT, result) == (p.ROOT / "locus.html").read_text()
    assert len(result["hashes"]) == 24
    for group, seeds in p.COHORTS.items():
        s = result["groups"][group]
        rows = []
        for seed in seeds:
            panel = [None] * 48
            for j in range(3):
                raw = p.preflight.read(p.ROOT / p.SEEDS[seed] / f"edit-{j}.json")
                panel[j::3] = raw["results"]
            rows += panel
        labels = [
            tuple(map("ABCD".index, pair))
            for pair in ("AB", "AC", "AD", "BC", "BD", "CD")
        ] * 16
        for name in p.WEIGHTS:
            table = s["effects"][name]
            ts = [r["weights"][name] for r in rows]
            joint = [
                wins(t["l"], a) and wins(t["u1"], b)
                for t, (a, b) in zip(ts, labels, strict=True)
            ]
            assert sum(joint) == table["joint"]
            swing = sum(
                t["u1"][b] - t["u1"][a] - t["l"][b] + t["l"][a]
                for t, (a, b) in zip(ts, labels, strict=True)
            )
            assert round(swing / 96, 8) == table["swing"]
            for i, j in enumerate((0, 1, 1, 0)):
                assert (
                    sum(
                        wins(t[str(i)], pair[j])
                        for t, pair in zip(ts, labels, strict=True)
                    )
                    == table["wins"][i]
                )
        for direction, index in (("pass", 1), ("cut", 0)):
            for name in p.PATHS:
                d = s["directions"][direction][name]
                seen = [
                    (
                        wins(r["paths"][direction]["value"], pair[index]),
                        wins(r["paths"][direction][name], pair[index]),
                    )
                    for r, pair in zip(rows, labels, strict=True)
                ]
                assert d["wins"] == sum(y for _, y in seen)
                assert d["gain"] == [
                    i for i, (x, y) in enumerate(seen, 1) if y and not x
                ]
                assert d["loss"] == [
                    i for i, (x, y) in enumerate(seen, 1) if x and not y
                ]
        for t in s["tests"].values():
            assert t["pass"] == (min(t["panels"] + t["lower"]) > t["threshold"])
    for k, v in result["replicated"].items():
        assert v == all(q["verdict"][k] for q in result["groups"].values())
