import numpy as np
import pytest

from experiments.cale import pivot_branch_report as r

p = r.p


def test_geometry_is_per_item_and_requires_disjoint_move():
    z = np.zeros((96, 2, 3, 3))
    z[..., :2] = 1
    assert all(j["pass"] for j in r.geometry(z))
    z[1, 1, 1, 2] = -0.03
    z[71, 1, 2, 1] = 1.04
    assert r.geometry(z)[1]["failed"] == [1, 71]
    z[2, 1, 2, 2] = 0.01
    with pytest.raises(ValueError, match="displacement"):
        r.geometry(z)


def test_selectivity_cannot_survive_failed_geometry_or_controls():
    a = {k: {m: np.zeros((96, 2)) for m in p.timing.METRICS.values()} for k in p.ARMS}
    tests = {k: {"pass": True} for k in p.terms({"A": a, "B": a})}
    gates = {l: {"pass": True} for l in "AB"}
    angles = {l: [{"pass": True}, {"pass": l == "A"}] for l in "AB"}
    tests["B.cut.rest_only.1.margin"]["pass"] = False
    tests["B.weight.0.wins"]["pass"] = False
    v = r.verdict(gates, tests, angles)
    assert v["A.selective.1"] and not v["B.selective.1"] and not v["B.selective.0"]
    assert not v["B.shared.1"] and v["B.shared.0"]
    assert not v["B.diminishing.1"] and v["B.spatial.1"]


def test_check_joint_and_rescue_directly_from_vocabulary():
    report = p.preflight.read(p.ROOT / "pivot-branch.json")
    assert report == r.main()
    raw = [
        p.preflight.read(p.ROOT / "pivot-278" / f"branch-{j}.json") for j in range(3)
    ]
    for i, w in enumerate(p.panels()):
        cohort = report["cohorts"][str(278 + i)]
        for j, l in enumerate("AB"):
            for t in range(2):
                joint = repair = select = common = 0
                for m, word in enumerate(w):
                    rec = raw[m % 3]["scores"][i * 64 + j * 32 + m // 3]
                    choices = []
                    for u in range(32):
                        a, b = rec["values"][2 * u + t]
                        name = word[3 * (t if u == 0 else 1 - t)]
                        choices.append(
                            a > b and rec["top"][2 * u + t][0] == ord(name) - 33
                        )
                    c = choices
                    assert c[8] == c[19] == c[29] and c[18] == c[28]
                    assert all(values[t] == values[8 + t] for values in rec.values())
                    z = (
                        all(c[k] for k in (0, 7, 8, 9, 10, 11, 12))
                        and not c[5]
                        and not c[13]
                    )
                    d = c[0] and not c[5] and c[8] and not c[18] and c[20]
                    strict = (
                        d
                        and c[25]
                        and c[26]
                        and not any(c[k] for k in (21, 22, 23, 24, 27))
                    )
                    joint += z
                    repair += d
                    select += strict
                    common += strict and z
                out = cohort["joint"][l][t]
                assert (joint, repair, select, common) == tuple(
                    out[k]
                    for k in (
                        "native_and_both_backgrounds",
                        "native_switch_loss_repair",
                        "also_all_controls",
                        "both_with_all_controls",
                    )
                )
                assert sum(out["cut"]["histogram"].values()) == 96
