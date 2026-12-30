"""Synthetic invalid cases for the mount and cross-letter comparison."""

import numpy as np
import pytest

from experiments.cale import pivot_olive_report as r


def test_top_token_is_not_an_exact_replay():
    native = [[2.0, 1.0, 0.0, 0.0, 0.0, 32, 33, 2.0, 1.0] for _ in range(64)]
    m = {
        "states": [False] * 64,
        "last": [False] * 64,
        "scores": [False] * 64,
        "changed": [False] * 64,
        "error": [0.125] * 64,
        "width": 200000,
        "packed": native,
    }
    r.data.validate_mount(m, native)
    m["scores"][0] = True
    with pytest.raises(ValueError, match="consistency"):
        r.data.validate_mount(m, native)
    m["error"][0] = 0
    m["changed"][0] = True
    with pytest.raises(ValueError, match="consistency"):
        r.data.validate_mount(m, native)
    m["changed"][0] = False
    m["last"][1] = True
    with pytest.raises(ValueError, match="consistency"):
        r.data.validate_mount(m, native)


def test_both_controls_required_for_specificity_but_cross_is_separate():
    zero = np.zeros((96, 3))

    def compare(good, rival, base=True):
        table = {
            k + ".open": (v + zero, {"plus": zero, "minus": zero}, ok)
            for k, v, ok in [
                ("AC", 2, True),
                ("BD", rival, True),
                ("ACmatch", 0.1, True),
                ("BDmatch", 0.1, good),
            ]
        }
        out = r.compare(table, base)
        return tuple(
            out[k]["margin"]["verdict"]["pos"] for k in ("AC.open", "AC.cross.open")
        )

    assert compare(True, 1) == (True, True)
    assert compare(False, 1) == (True, False)
    assert compare(True, 2) == (True, False)
    assert compare(True, -3) == (True, False)
    assert compare(True, 1, False) == (False, False)


def test_every_condition_uses_own_start_and_replicates_on_both_panels():
    def get(*path):
        return np.full((96, 3), int(path == ("values", "end")), float)

    ctx = {
        "baseline": {"eligible": True},
        "controls": {k: {"matched": True} for k in r.data.EDGES},
    }
    result, series = r.measure(get, ctx)
    assert len(r.data.EDGES) == 49 and r.tally(result) == 954
    assert series["ACrest.attn.margin"].mean() == 1.0
    assert series["AC.open.margin"].mean() == 0.0
    passed = r.paired.combine([result["comparisons"]] * 4)
    yes = r.replicated([passed, passed])["margin"]["pos"]
    assert "ACrest.attn" in yes and "AC.block" not in yes
    ctx["controls"]["ACrest.attn"]["matched"] = False
    changed, _ = r.measure(get, ctx)
    alt = r.paired.combine([result["comparisons"]] * 3 + [changed["comparisons"]])
    assert "ACrest.attn" not in r.replicated([passed, alt])["margin"]["pos"]


def test_bd_alignment_keeps_worker_and_stem_order(monkeypatch):
    raw = [["EEEEE" + a, "EEEEE" + b] for a, b in [("D", "B"), ("B", "D")] * 48]
    monkeypatch.setattr(r.p, "pairs", lambda: raw * 5)
    jobs = [
        [None] * 24
        + [{"x": [[j, ord(w[-1])] for j in range(k, 96, 3) for w in raw[j]]}]
        for k in range(3)
    ]
    z = r.data.read(jobs, 24, "x")
    assert z.shape == (96, 2, 2) and (z[:, :, 0] == np.arange(96)[:, None]).all()
    assert (z[:, :, 1] == [66, 68]).all()
