import numpy as np

from experiments.cale import pivot_sites_report as r

p = r.p


def test_geometry_and_drop_gate_specificity():
    q = {
        k: {m: np.zeros((96, 2)) for m in ("native", "gap", "other", "target_gap")}
        for k in p.ARMS
    }
    terms = p.terms({"A": q, "B": q})
    tests = {k: {"pass": True} for k in terms}
    g = {k: {"pass": True} for k in "AB"}
    a = {l: [{"pass": l == "A"}, {"pass": True}] for l in "AB"}
    tests["A.weight.0.margin"]["pass"] = False
    tests["B.cross.loss.1.wins"]["pass"] = False
    d = r.verdict(g, tests, a)
    assert not d["A.specific.0"] and not d["B.lines.0"]
    assert d["B.specific.0"] and d["B.lines.1"] and not d["B.cross.1"]


def test_independent_position_and_column_intersections():
    report = p.preflight.read(p.ROOT / "pivot-sites.json")
    assert report == r.main()
    raw = [p.preflight.read(p.ROOT / "pivot-282" / f"sites-{j}.json") for j in range(3)]
    for i, words in enumerate(p.panels()):
        group = report["cohorts"][str(282 + i)]
        for j, l in enumerate("AB"):
            for t in (0, 1):
                masks = []
                for ix, w in enumerate(words):
                    rec = raw[ix % 3]["scores"][i * 64 + j * 32 + ix // 3]
                    hits = []
                    for k in range(32):
                        n = k * 2 + t
                        a, b = rec["values"][n]
                        target = ord(w[(t if k in (0, 30) else (1 - t)) * 3]) - 33
                        hits.append(a > b and rec["top"][n][0] == target)
                    assert hits[8] == hits[27]
                    masks.append(hits)
                x = np.array(masks, dtype=int).T
                e = x[0] * (1 - x[5]) * x[8]
                site = e * x[9] * (1 - x[10]) * (1 - x[21]) * (1 - x[22]) * (1 - x[23])
                repair = e * (1 - x[24]) * x[25] * x[26] * x[28] * (1 - x[29])
                both = site * repair * x[11] * (1 - x[12]) * x[13] * (1 - x[14])
                a = group["joint"][l][t]
                assert (
                    a["lines_controlled"] == site.sum()
                    and a["selective_repair"] == repair.sum()
                )
                assert a["combined"] == both.sum()
                diff = x[8] - x[24] - np.maximum(x[0] - x[30], x[7] - x[31])
                assert (
                    abs(group["tests"][f"{l}.specific.{t}.wins"]["mean"] - diff.mean())
                    < 1e-8
                )
