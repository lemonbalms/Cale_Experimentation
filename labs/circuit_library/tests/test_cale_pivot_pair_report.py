from collections import Counter

import numpy as np

from experiments.cale import pivot_pair_report as r
from experiments.cale import preflight

p = r.p


def test_results_from_vocabulary_without_postselection():
    report = preflight.read(p.ROOT / "pivot-pair.json")
    assert report == r.main()
    raw = [preflight.read(p.ROOT / "pivot-284" / f"pair-{j}.json") for j in range(3)]
    for i, words in enumerate(p.panels()):
        g = report["cohorts"][p.GROUPS[i]]
        for j, l in enumerate("AB"):
            for t in range(2):
                wins = []
                for n, w in enumerate(words):
                    rec = raw[n % 3]["scores"][i * 64 + j * 32 + n // 3]
                    line = []
                    for k in range(32):
                        u = 2 * k + t
                        a, b = rec["values"][u]
                        index = (t if k == 0 or k >= 20 else 1 - t) * 3
                        line.append(a > b and rec["top"][u][0] == ord(w[index]) - 33)
                    wins.append(line)
                x = np.array(wins, dtype=int).T
                a = g["joint"][l][t]
                used = (
                    x[0]
                    * (1 - x[8])
                    * x[15]
                    * x[11]
                    * (1 - x[12])
                    * (1 - x[17])
                    * (1 - x[18])
                    * (1 - x[19])
                )
                assert a["controlled"] == used.sum()
                assert (
                    Counter(f"{x[9][n]}{x[10][n]}" for n in np.flatnonzero(used))
                    == a["first_second"]
                )
                for op, u, v in (
                    ("swap", 20, 23),
                    ("neutral", 25, 26),
                    ("zero", 28, 29),
                ):
                    loss = x[0] * (1 - x[u]) * x[v] * x[v + 1]
                    assert a["native"][op]["intact_neighbors"] == loss.sum()
                    assert a["native"][op]["joint"] == (loss * used).sum()
                    diff = x[0] * x[v] * x[v + 1] - x[u]
                    assert (
                        abs(
                            g["tests"][f"{l}.native.{op}.{t}.wins"]["mean"]
                            - diff.mean()
                        )
                        < 1e-8
                    )


def test_gate_and_exchange_are_independent():
    x = {
        a: {k: np.zeros((96, 2)) for k in ("native", "gap", "other", "target_gap")}
        for a in p.ARMS
    }
    tests = {k: {"pass": True} for k in p.terms({"A": x, "B": x})}
    gates = {l: {"pass": l == "A"} for l in "AB"}
    angles = {l: [{"pass": False}, {"pass": True}] for l in "AB"}
    tests["A.increment.first.1.margin"]["pass"] = False
    v = r.verdict(gates, tests, angles)
    assert v["A.native.zero.0"] and not v["A.base.0"]
    assert not v["A.joint.1"] and v["A.increment.second.1"]
    assert not v["B.native.swap.1"]
