"""Recompute interaction signs, propagation contrasts and paired transfer counts."""

import numpy as np
import pytest

from experiments.cale import pivot_fork_report as f
from tests.test_cale_pivot_splice_report import rows


def test_transfer_and_suppression_require_both_targets_and_explicit_interaction():
    data = {
        l: {
            k: {
                metric: np.zeros((96, 2))
                for metric in ("native", "gap", "other", "target_gap")
            }
            for k in f.p.ARMS
        }
        for l in "AB"
    }
    gates = {l: {"pass": True} for l in data}
    checks = {
        l: [
            {
                f"{mode}.{site}": {"pass": True, "controls": {"pass": True}}
                for mode in f.p.MODE
                for site in f.p.SITES
            }
            for t in (0, 1)
        ]
        for l in data
    }
    tests = {k: {"pass": True} for k in f.terms(data)}
    assert len(tests) == 928
    tests["A.gain.free.swap.negative.0.margin"]["pass"] = False
    tests["B.loss.last.two.specific.1.wins"]["pass"] = False
    checks["A"][1]["free.two"]["controls"]["pass"] = False
    d = f.verdict(gates, tests, checks)
    assert d["A.two.shared.0"] and not d["A.free.antagonism.0"]
    assert (
        d["B.last.two.swap.1"]
        and not d["B.two.shared.1"]
        and not d["B.last.antagonism.1"]
    )
    assert d["A.free.two.swap.1"] and not d["A.free.two.transfer.1"]
    assert d["B.free.joint_cut.1"]
    with pytest.raises(ValueError, match="layer sequence"):
        f.audit([{"reads": []}] * 96)


def verify(report, key):
    study = f.p.Study(key)
    for data, compare, records, audit, t in rows(study, report):
        actual = data[:, 1:31].reshape(2, 2, 3, 5, 96)
        for k, label in enumerate(("loss", "gain")):
            sign = 2 * k - 1
            m = actual[k] * sign
            ref = sign * data[k, 0]
            for i, mode in enumerate(("last", "free")):
                for j, site in enumerate(("three", "two", "both")):
                    prefix = f"{label}.{mode}.{site}."
                    swap, cut, moved, rotate, replay = m[i, j]
                    np.testing.assert_array_equal(replay, ref)
                    compare(prefix + "swap", swap - ref)
                    compare(prefix + "cut", cut - ref)
                    compare(
                        prefix + "specific", np.minimum(swap - moved, swap - rotate)
                    )
                for j, op in enumerate(("swap", "cut")):
                    a, b, c = m[i, :, j]
                    prefix = f"{label}.{mode}.{op}."
                    compare(prefix + "negative", (b - ref) - (c - a))
                    compare(prefix + "positive", (c - a) - (b - ref))
                    compare(prefix + "two_over_joint", b - c)
                    compare(prefix + "late", b - a)
                    compare(prefix + "joint_over_three", c - a)
                    compare(prefix + "joint_over_two", c - b)
                    compare(prefix + "three_over_joint", a - c)
            for j, op in enumerate(("swap", "cut")):
                for pos, site in enumerate(("three", "two", "both")):
                    diff = m[1, pos, j] - m[0, pos, j]
                    compare(f"{label}.more.{site}.{op}", diff)
                    compare(f"{label}.less.{site}.{op}", -diff)
        geom = np.array([[z[2] for z in r["reads"]] for r in records])
        for pos, mode in enumerate(("last", "free")):
            for name, start, stop in (("three", 0, 1), ("two", 1, 2), ("both", 2, 4)):
                sub = geom[:, :, pos * 4 + start : pos * 4 + stop, :, t, :]
                detail = audit[mode + "." + name]["controls"]
                assert np.max(abs(sub[:, :, :, 1, 3])) == detail["cos"]
                assert np.max(sub[:, :, :, 0, 2]) == detail["move"][1]


def test_frozen_fork_recount():
    verify(f, "fork")
