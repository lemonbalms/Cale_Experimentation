"""Independent examples for ordering, rival gates and counterfactual baselines."""

import numpy as np
import pytest

from experiments.cale import pivot_teak_report as report

e, p = report.e, report.p
d = e.data


def test_read_recovers_alphabetical_bd_across_three_strided_workers(monkeypatch):
    rows = [("UVWXYD", "UVWXYB") if j % 5 else ("UVWXYB", "UVWXYD") for j in range(480)]
    monkeypatch.setattr(p, "pairs", lambda: rows)
    jobs = []
    for j in range(3):
        arr = [[i, ord(w[-1])] for i in range(288 + j, 384, 3) for w in rows[i]]
        jobs.append([{"key": arr}] * 40)
    t = d.read(jobs, 24, "key")
    assert t.shape == (96, 2, 2)
    assert (t[:, :, 1] == [66, 68]).all() and (
        t[:, :, 0] == np.arange(288, 384)[:, None]
    ).all()
    assert (d.endpoints(rows, 25) == [33, 35]).all()
    assert (d.endpoints(rows, 24) == 52).all()


def test_bd_never_uses_ac_or_wrong_cue_for_first():
    x = np.array([[7, 8, 1, 6, 8, 33, 52, 8, 8]], dtype=float)
    assert e.metrics(x, np.array([52]), "D").tolist() == [[-2, 0, 0]]
    assert e.metrics(x, np.array([33]), "B").tolist() == [[2, 0, 0]]
    assert e.metrics(x, np.array([35]), "D").tolist() == [[-2, -2, 0]]


def test_matched_effect_can_reject_while_shift_cancels_from_transfer():
    def read(kind, key, endpoint=None):
        if kind == "controls":
            base = key.split(".")[-1]
            v = {
                "full": 0,
                "open": 0,
                "block": 0,
                "act": 0,
                "up": 0,
                "actLast": 1,
                "upLast": 1,
            }[base]
        elif kind == "scores":
            v = {"start": 0, "end": 4, "only": 2, "except": 0, "act": 1, "up": 1}[
                key.split(".")[-1]
            ]
            if key == "match.only":
                v = -2
        else:
            v = (0 if endpoint == "start" else 4) + (7 if key.endswith(".edit") else 0)
        return np.full((96, 3), float(v))

    ctx = {"valid": True, "controls": {s: {"matched": True} for s in d.CONTROLS}}
    r, t = e.measure(read, ctx, {k: {"valid": True} for k in d.EDITS})
    assert report.tally(r) == 762
    got = r["comparisons"]["eight.open"]["margin"]
    assert got["tests"]["pos.plus"]["pass"] and got["tests"]["pos.zero"]["pass"]
    assert not got["tests"]["pos.matched"]["pass"] and not got["verdict"]["pos"]
    assert all(t["eight.cut.change.margin"] == 0)
    assert all(t["eight.cut.level.margin"] == -7)
    assert all(t["eight.cut.startShift.margin"] == 7)
    params = {k: {"valid": k != "match.axis"} for k in d.EDITS}
    r, _ = e.measure(read, ctx, params)
    tests = r["comparisons"]
    assert not tests["eight.axis.change"]["margin"]["valid"]
    assert tests["eight.axis.level"]["margin"]["valid"]
    assert tests["eight.cut.change"]["margin"]["valid"]


def test_inconsistent_parameter_norm_is_rejected():
    selections = p.select([0] * 512, [1] * 512)
    stats = {}
    for label in d.EDITS:
        k, mode = label.split(".")
        n = len(selections[k])
        length = n if mode == "cut" else n / 4
        stats[label] = {
            "gram": (np.array([[1.0, 0, 0], [0, 1, -1], [0, -1, 1]]) * length).tolist(),
            "original": n**0.5 / 2,
            "remaining": 0.0,
            "ideal": length**0.5,
        }
    assert all(r["valid"] for r in d.parameters(stats, selections, [1] * 512).values())
    stats["one.axis"]["remaining"] = 0.2
    assert not d.parameters(stats, selections, [1] * 512)["one.axis"]["valid"]
    stats["one.cut"]["ideal"] = 1.5
    with pytest.raises(ValueError, match="parameter norm"):
        d.parameters(stats, selections, [1] * 512)


def test_path_requires_open_block_and_both_weight_contrasts():
    got = [
        "eight." + k for k in ("open", "cut.change", "cut.level", "act", "axis.change")
    ]
    assert report.requirements(got)["weights"] == []
    out = report.requirements([*got, "eight.block", "eight.actLast"])
    assert out == {
        "products": ["eight"],
        "weights": ["eight"],
        "projection": [],
        "act": ["eight"],
        "up": [],
    }
