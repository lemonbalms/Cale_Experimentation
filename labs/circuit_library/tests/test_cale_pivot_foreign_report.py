"""Recount disjoint-list positions without the summarizer's donor indexing."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_foreign_report as r

p = r.p


def test_missing_direction_sign_and_dose_each_preclude_transfer():
    gates = {
        k: [{arm: {"pass": True} for arm in ("clean", "natural")} for _ in range(2)]
        for k in p.FORMATS
    }
    checks = {
        k: [[{op: {"pass": True} for op in p.OPS} for t in range(2)] for i in range(2)]
        for k in p.FORMATS
    }
    x = {
        k: [
            {
                arm: {
                    tag: np.zeros((96, 2))
                    for specs in r.LABELS.values()
                    for tag in specs[:2]
                }
                for arm in r.ARMS
            }
            for role in range(2)
        ]
        for k in p.FORMATS
    }
    terms = r.terms(x)
    assert len(terms) == 1088 and p.FAMILY == 4096
    tests = {n: {"pass": True} for n in terms}
    assert all(r.verdict(gates, checks, tests).values())
    tests["copy.0.0.delta.own.sign.margin"]["pass"] = False
    tests["copy.1.1.foreign.donor.against_same.wins"]["pass"] = False
    checks["koA"][1][0]["same"]["pass"] = False
    gates["koA"][0]["natural"]["pass"] = False
    v = r.verdict(gates, checks, tests)
    assert not v["copy.0.delta.own"] and v["copy.0.delta.donor"]
    assert not v["copy.1.foreign.donor"] and v["copy.1.foreign.own"]
    assert not v["koA.1.within"] and not v["koA.0.foreign.own"]
    gates["koA"][0]["natural"]["pass"] = True
    v = r.verdict(gates, checks, tests)
    assert v["koA.0.within"] and not v["koA.0.foreign.own"]
    with pytest.raises(ValueError, match="collision"):
        r.decode([("ABCD", "DEFG")], [], 0)


def test_recipient_and_donor_counts_and_exact_tests():
    result = json.loads((p.ROOT / "pivot-foreign.json").read_text())
    assert r.main() == result
    records, _, _ = r.read(p.ROOT)
    for j, (group, pairs) in enumerate(zip(p.GROUPS, p.panels(), strict=True)):
        cohort = result["cohorts"][group]
        for l, fmt in enumerate(p.FORMATS):
            start = (2 * j + l) * 96
            rows = records[start : start + 96]
            for role in (0, 1):
                for t in (0, 1):
                    counts = {}
                    for index, arm in enumerate(r.ARMS):
                        pos = index * 4 + role * 2 + t
                        out = []
                        for pair, row in zip(pairs, rows, strict=True):
                            v = row["scores"]
                            best = v["top"][pos][0]
                            original, opposite = (
                                pair[role][3 * t],
                                pair[role][3 - 3 * t],
                            )
                            same, donor = (
                                pair[1 - role][3 * t],
                                pair[1 - role][3 - 3 * t],
                            )
                            true = []
                            for c in (original, opposite, donor, same):
                                target = ord(c) - 33
                                true.append(
                                    v["letters"][pos][target - 32]
                                    - v["values"][pos][int(target == best)]
                                )
                            out.append(true)
                        counts[arm] = np.asarray(out)
                        score = cohort["scores"][fmt][role][arm]
                        for k, (target, margin, _) in enumerate(r.LABELS.values()):
                            x = counts[arm][:, k]
                            assert int((x > 0).sum()) == score[target][t]
                            assert abs(x.mean() - score[margin][t]) < 1e-8
                    for i, (label, (_, _, sign)) in enumerate(r.LABELS.items()):
                        for metric in ("wins", "margin"):
                            key = f"{fmt}.{role}.{t}."

                            def verify(
                                name, diff, key=key, metric=metric, cohort=cohort
                            ):
                                obs = cohort["tests"][key + name + "." + metric]
                                np.testing.assert_allclose(
                                    diff.reshape(4, 24).mean(1),
                                    obs["panels"],
                                    atol=1e-8,
                                )
                                assert abs(diff.mean() - obs["mean"]) < 1e-8

                            y = {
                                k: sign
                                * (
                                    (v[:, i] > 0).astype(int)
                                    if metric == "wins"
                                    else v[:, i]
                                )
                                for k, v in counts.items()
                            }
                            for op in p.OPS:
                                pref = f"{op}.{label}."
                                a = y[op + ".swap"]
                                verify(pref + "clean", a - y["clean"])
                                verify(pref + "natural", a - y["natural"])
                                verify(
                                    pref + "matched",
                                    np.minimum(
                                        a - y[op + ".move"], a - y[op + ".rotate"]
                                    ),
                                )
                                if op in ("foreign", "delta"):
                                    verify(pref + "sign", a - y["negative"])
                                    verify(
                                        pref + "against_same",
                                        np.minimum.reduce(
                                            [
                                                a - y["same." + k]
                                                for k in ("swap", "move", "rotate")
                                            ]
                                        ),
                                    )
                    for op in ("foreign", "delta"):
                        for metric in ("wins", "margin"):

                            def diff(arm, t=metric, counts=counts):
                                margins = counts[arm][:, 1:3]
                                a, b = (
                                    (margins > 0).astype(int)
                                    if t == "wins"
                                    else margins
                                ).T
                                return a - b

                            d = diff(op + ".swap") - diff("clean")
                            for dest, s in (("own", 1), ("donor", -1)):
                                entry = cohort["tests"][
                                    f"{fmt}.{role}.{t}.{op}.prefer_{dest}.{metric}"
                                ]
                                assert abs(entry["mean"] - s * d.mean()) < 1e-8
    records[0]["reads"][0][2][0][0][0][0][0] += 1
    with pytest.raises(ValueError, match="energy pairing"):
        r.audit(records[:96])
