"""Independent score, metadata and attribution checks for V weight edits."""

import numpy as np
import pytest

from experiments.cale import pivot_rank_report as r
from experiments.cale import preflight

p = r.p


def test_bad_controls_or_recovery_prevent_a_parameter_claim():
    obj = {"base": "a" * 64, "axis_cos": 0.1}
    for axis in p.AXES:
        obj[axis] = {"axis": "b" * 64, "restore": obj["base"], "signal": 2}
        for k, ch in zip(p.EDITS[:3], "cde", strict=True):
            obj[axis][k] = {
                "matrix": ch * 64,
                "size": 2,
                "relative_error": 0.01,
                "cos": int(k == "remove"),
            }
    assert all(r.matrices([(32, obj)]).values())
    obj["induced"]["plus"]["size"] = 2.1
    ok = r.matrices([(32, obj)])
    assert not ok["induced"] and ok["original"]
    obj["original"]["restore"] = "b" * 64
    with pytest.raises(ValueError, match="weight identity"):
        r.matrices([(32, obj)])


def test_clean_loss_does_not_demonstrate_an_induced_contrast():
    x = {
        l: {
            k: {m: np.zeros((96, 2)) for m in ("native", "gap", "other", "target_gap")}
            for k in p.ARMS
        }
        for l in "AB"
    }
    tests = {k: {"pass": True} for k in r.terms(x)}
    assert len(tests) == 152
    gates = {l: {"pass": True} for l in "AB"}
    checks = {
        l: [{"source": True, **{a: {"pass": True} for a in p.AXES}} for t in (0, 1)]
        for l in "AB"
    }
    assert all(r.verdict(gates, tests, checks).values())
    tests["A.induced.difference.specific.1.wins"]["pass"] = False
    checks["B"][0]["source"] = False
    d = r.verdict(gates, tests, checks)
    assert not d["A.induced.signal.1"] and d["A.induced.pair.1"]
    assert d["B.original.clean.0"] and not d["B.original.signal.0"]


def test_every_held_out_parameter_score_and_difference():
    study = p.Study()
    report = preflight.read(study.ROOT / "pivot-vrank.json")
    assert report == r.main()
    shards = [
        preflight.read(study.ROOT / f"pivot-304/vrank-{j}.json") for j in range(3)
    ]
    for cohort, tag in enumerate(p.GROUPS):
        obj = report["cohorts"][tag]
        for m, l in enumerate("AB"):
            for t in (0, 1):
                data = np.zeros((2, 32, 96))
                for i, w in enumerate(study.panels()[cohort]):
                    shard = shards[i % 3]
                    n = cohort * 64 + m * 32 + i // 3
                    assert shard["words"][n] == w
                    record = shard["scores"][n]
                    for a, b in p.REPLAYS:
                        for f in record.values():
                            assert f[2 * p.I[a] + t] == f[2 * p.I[b] + t]
                    for j in range(32):
                        k = 2 * j + t
                        best = record["top"][k][0]
                        high, low = record["values"][k]
                        for u, ix in enumerate((3 * t, 3 * (1 - t))):
                            target = ord(w[ix]) - 33
                            delta = record["letters"][k][target - 32] - (
                                low if best == target else high
                            )
                            assert (delta > 0) == (target == best and high > low)
                            data[u, j, i] = delta
                for k, name in enumerate(p.ARMS):
                    source = obj["scores"][l][name]
                    for u, (gap, win) in enumerate(
                        (("gap", "native"), ("target_gap", "other"))
                    ):
                        assert np.isclose(
                            source[gap][t], data[u, k].mean(), rtol=0, atol=1e-8
                        )
                        assert source[win][t] == (data[u, k] > 0).sum()
                for mode, (a, b) in (
                    ("wins", (data > 0).astype(int)),
                    ("margin", data),
                ):
                    effects = {
                        "anchor": b[7],
                        "second": b[9] - b[8],
                        "specific": b[9] - b[11:15].max(0),
                    }
                    slots = [1, 2, 3, 4, 5, 6, 10, *range(15, 32)]
                    for i, axis in enumerate(("induced", "original")):
                        q = np.array(slots[12 * i : 12 * (i + 1)]).reshape(4, 3)
                        for tag, v, baseline in (
                            ("clean", a[q[:, 0]], a[0]),
                            ("first", b[q[:, 1]], b[8]),
                            ("pair", b[q[:, 2]], b[9]),
                            ("difference", b[q[:, 2]] - b[q[:, 1]], b[9] - b[8]),
                        ):
                            assert np.array_equal(v[3], baseline)
                            effects[f"{axis}.{tag}"] = baseline - v[0]
                            effects[f"{axis}.{tag}.specific"] = v[1:3].min(0) - v[0]
                    assert len(effects) == 19
                    for key, diff in effects.items():
                        trial = obj["tests"][f"{l}.{key}.{t}.{mode}"]
                        assert abs(trial["mean"] - diff.mean()) < 1e-8
                        assert np.allclose(trial["panels"], diff.reshape(4, 24).mean(1))
    for key, value in report["replicated"].items():
        assert value == all(q["verdict"][key] for q in report["cohorts"].values())
