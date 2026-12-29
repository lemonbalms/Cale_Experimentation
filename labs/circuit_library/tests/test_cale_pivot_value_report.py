"""Read every vocabulary score and independently reconstruct the switch contrasts."""

import numpy as np
import pytest

from experiments.cale import pivot_value_report as v
from experiments.cale import pivot_vcontrol_report as c
from experiments.cale import preflight


def test_failure_in_one_signal_does_not_promote_another():
    gates = {l: {"pass": True} for l in "AB"}
    audit = {l: [{"pass": True} for _ in range(2)] for l in "AB"}
    x = {
        l: {tag: {k: np.zeros((96, 2)) for k in v.METRICS.values()} for tag in v.p.ARMS}
        for l in "AB"
    }
    tests = {key: {"pass": True} for key in v.terms(x)}
    assert len(tests) == 320 and all(v.verdict(gates, tests, audit).values())
    tests["A.history.drop.00.1.margin"]["pass"] = False
    tests["A.linear.add.1.0.wins"]["pass"] = False
    a = v.verdict(gates, tests, audit)
    assert not a["A.history.1"] and a["A.final.1"]
    assert not a["A.history.11.0"] and not a["A.final.10.0"] and a["A.indexed.0"]
    assert not a["A.history.over.00.1"] and a["A.history.over.10.1"]
    audit["B"][0]["pass"] = False
    assert not v.verdict(gates, tests, audit)["B.source.0"]


def test_native_controls_are_independent_of_induced_effect():
    gates = {l: {"pass": True} for l in "AB"}
    audit = {
        l: [
            {
                "source": {"failed": [1]},
                **{a: {"pass": True} for a in ("open", "solo", "native")},
            }
            for t in range(2)
        ]
        for l in "AB"
    }
    x = {
        l: {
            tag: {
                k: np.zeros((96, 2)) for k in ("native", "gap", "other", "target_gap")
            }
            for tag in c.p.ARMS
        }
        for l in "AB"
    }
    tests = {key: {"pass": True} for key in c.terms(x)}
    assert len(tests) == 104
    d = c.verdict(gates, tests, audit)
    assert d["B.native.0"] and not d["B.induced.0"]
    audit["B"][0]["source"]["failed"] = []
    tests["B.native.gain.specific.0.wins"]["pass"] = False
    d = c.verdict(gates, tests, audit)
    assert d["B.induced.0"] and not d["B.native.0"] and d["B.loss.0"]


def read(study, jobs, g, l, t):
    gap = np.zeros((2, 32, 96))
    for n, w in enumerate(study.panels()[g]):
        job, s = n % 3, g * 64 + l * 32 + n // 3
        r = jobs[job]["scores"][s]
        assert w == jobs[job]["words"][s]
        for k in range(32):
            idx = 2 * k + t
            high, second = r["values"][idx]
            best = r["top"][idx][0]
            for b, pos in enumerate((t, 1 - t)):
                target = ord(w[pos * 3]) - 33
                gap[b, k, n] = r["letters"][idx][target - 32] - (
                    second if target == best else high
                )
                assert (gap[b, k, n] > 0) == (target == best and high > second)
        for left, right in study.REPLAYS:
            for field in r.values():
                assert field[2 * study.I[left] + t] == field[2 * study.I[right] + t]
    return gap


def test_recount_all_projected_value_results():
    check_scores(v)


def test_recount_all_receiver_control_results():
    check_scores(c)


def check_scores(report):
    study = report.p.Study()
    d = preflight.read(study.ROOT / f"pivot-{study.key}.json")
    assert d == report.main()
    jobs = [
        preflight.read(
            study.ROOT / f"pivot-{study.GROUPS[0]}" / f"{study.key}-{j}.json"
        )
        for j in range(3)
    ]
    for g, tag in enumerate(study.GROUPS):
        result = d["cohorts"][tag]
        for l, label in enumerate("AB"):
            for t in range(2):
                gaps = read(study, jobs, g, l, t)
                w = (gaps > 0).astype(int)
                for k, name in enumerate(study.ARMS):
                    x = result["scores"][label][name]
                    for b, key in enumerate(("native", "other")):
                        assert x[key][t] == w[b, k].sum()
                        assert (
                            abs(x[("gap", "target_gap")[b]][t] - gaps[b, k].mean())
                            < 1e-8
                        )
                joint = result["joint"][label][t]
                if report == v:
                    cells = w[1, [6, 10, *range(15, 28), 9]]
                    for j, role in enumerate(
                        ("background", "indexed", "history", "final")
                    ):
                        truth = np.arange(16)[:, None] >> (3 - j) & 1
                        examples = (
                            (cells == truth).all(0)
                            & (w[0, 0] == 1)
                            & (w[1, [8, 11, 12, 13, 14]].sum(0) == 0)
                        )
                        assert joint[role] == np.flatnonzero(examples).tolist()
                for m, (native, a) in (("wins", w), ("margin", gaps)):
                    effects = {
                        "anchor": a[7],
                        "control": a[7] - a[[0, 2, 3, 5]].max(0),
                        "second": a[9] - a[8],
                        "specific": a[9] - a[11:15].max(0),
                    }
                    if report == v:
                        z = a[[6, 10, *range(15, 28), 9]]
                        for e in range(2):
                            b = z[8 * e : 8 * e + 8]
                            for key, i, j in [
                                ("joint", 7, 0),
                                ("linear.add", 3, 0),
                                ("linear.drop", 7, 4),
                                ("indexed.add", 4, 0),
                                ("indexed.drop", 7, 3),
                                ("linear.over", 3, 4),
                            ]:
                                effects[f"{key}.{e}"] = b[i] - b[j]
                            for k in range(2):
                                q = b[k * 4 : k * 4 + 4]
                                for name, i, j in (("history", 2, 1), ("final", 1, 2)):
                                    effects[f"{name}.add.{e}{k}"] = q[i] - q[0]
                                    effects[f"{name}.drop.{e}{k}"] = q[3] - q[j]
                                    effects[f"{name}.over.{e}{k}"] = q[i] - q[j]
                    else:
                        effects.update(
                            {
                                "open": a[9] - a[6],
                                "open.specific": a[9] - a[15:19].max(0),
                                "solo": a[10] - a[8],
                                "solo.specific": a[10] - a[26:30].max(0),
                                "native.loss": native[0] - native[20],
                                "native.gain": a[20] - a[0],
                                "native.loss.specific": native[21:25].min(0)
                                - native[20],
                                "native.gain.specific": a[20] - a[21:25].max(0),
                                "native.mean": native[0] - native[31],
                            }
                        )
                    assert len(effects) * 8 == len(result["tests"])
                    for key, changes in effects.items():
                        test = result["tests"][f"{label}.{key}.{t}.{m}"]
                        assert test["mean"] == pytest.approx(changes.mean(), abs=1e-8)
                        assert np.allclose(
                            changes.reshape(4, 24).mean(1), test["panels"]
                        )
    for key, val in d["replicated"].items():
        assert val == all(q["verdict"][key] for q in d["cohorts"].values())


def test_control_norm_reductions_allow_only_one_float32_step_between_kernels():
    raw = preflight.read(c.p.Study().ROOT / "pivot-302/vcontrol-0.json")
    row = raw["audit"][0]
    u = row["targets"][0][2][0][0]
    x = np.float32(u[0][0])
    y = np.nextafter(x, np.float32(2 * x))
    u[2][0] = u[3][0] = float(y)
    assert c.audit([row] * 96)[0]["open"]["pass"]
    u[2][0] = float(x)
    with pytest.raises(ValueError, match="unequal reference"):
        c.audit([row] * 96)
    u[2][0] = u[3][0] = float(np.nextafter(y, np.float32(2 * x)))
    with pytest.raises(ValueError, match="unequal reference"):
        c.audit([row] * 96)
