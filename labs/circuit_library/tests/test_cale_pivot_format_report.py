import numpy as np
import pytest

from experiments.cale import pivot_format_report as r
from experiments.cale import preflight

p = r.p


@pytest.mark.parametrize("key", ["fixed", "shift"])
def test_native_miss_blocks_shared_claims(key):
    spec = p.Study(key)
    x = {a: {k: np.zeros((96, 2)) for k in ("other", "target_gap")} for a in spec.ARMS}
    tests = {k: {"pass": True} for k in p.terms(key, {"A": x, "B": x})}
    gates = {l: {c: {"pass": l == "B" or c != "00"} for c in p.LAYOUTS} for l in "AB"}
    d = r.verdict(key, gates, tests)
    assert not d["A.00.base.0"] and d["B.00.base.0"]
    if key == "shift":
        assert not d["A.front.0"] and not d["A.all_lf.1"]
    else:
        assert not d["A.all_pair.1"] and not d["A.first.lf.0"]


@pytest.mark.parametrize("key", ["fixed", "shift"])
def test_all_layouts_from_top_two(key):
    spec = p.Study(key)
    report = preflight.read(spec.ROOT / f"pivot-{key}.json")
    assert report == r.main(key)
    raw = [
        preflight.read(spec.ROOT / ("pivot-" + spec.GROUPS[0]) / f"{key}-{j}.json")
        for j in range(3)
    ]
    for i, words in enumerate(spec.panels()):
        cohort = report["cohorts"][spec.GROUPS[i]]
        for j, l in enumerate("AB"):
            for t in range(2):
                wins = []
                for n, w in enumerate(words):
                    rec = raw[n % 3]["scores"][64 * i + 32 * j + n // 3]
                    entry = []
                    for k, tag in enumerate(spec.ARMS):
                        u = k * 2 + t
                        a, b = rec["values"][u]
                        col = t if tag.endswith(".clean") else 1 - t
                        entry.append(a > b and rec["top"][u][0] == ord(w[3 * col]) - 33)
                    wins.append(entry)
                m = np.array(wins, dtype=int).T.reshape(4, 8, 96)
                for b, c in enumerate(p.LAYOUTS):
                    x = m[b]
                    assert x[0].sum() == cohort["gate"][l][c]["sides"][t]["wins"]
                    for k, tag in enumerate(spec.ARMS[8 * b : 8 * b + 8]):
                        field = "native" if k == 0 else "other"
                        assert x[k].sum() == cohort["scores"][l][tag][field][t]
                    if key == "fixed":
                        delta = np.minimum(x[6] - x[2], x[3] - x[7])
                        label = "pair"
                    else:
                        delta = x[4] - np.maximum(x[2], x[5])
                        label = "lf"
                    actual = cohort["tests"][f"{l}.{c}.{label}.{t}.wins"]["mean"]
                    assert abs(delta.mean() - actual) < 1e-8
                if key == "fixed":
                    gains = m[:, 6] - m[:, 2]
                    for name, idx in (("first", 1), ("second", 2)):
                        expected = (
                            gains[0] + gains[idx] - gains[3 - idx] - gains[3]
                        ).mean()
                        assert (
                            abs(
                                expected
                                - cohort["tests"][f"{l}.{name}.lf.{t}.wins"]["mean"]
                            )
                            < 1e-8
                        )
