"""Falsify cue selection, rotation gates, arithmetic and restoration claims."""

import numpy as np
import pytest

from experiments.cale import pivot_fir as p
from experiments.cale import pivot_fir_data as d
from experiments.cale import pivot_fir_effects as fx
from experiments.cale import pivot_fir_report as report


def test_both_orders_include_coupling_and_have_consistent_orientation():
    a, b, c, e = [np.array(x, dtype=float) for x in ([3, 6], [1, 1], [5, 2], [7, 0])]
    left, right = fx.order(a, b, c, e)
    np.testing.assert_array_equal(left, [0, 3.5])
    np.testing.assert_array_equal(right, [-4, 2.5])
    back = fx.order(e, c, b, a)
    np.testing.assert_array_equal(-left, back[0])
    np.testing.assert_array_equal(-right, back[1])


def test_recovered_clean_wins_are_not_gains_on_preexisting_errors():
    z = fx.transitions(
        [0, -1, 0, -1, 1, 1, 1, 1],
        [-1, 0, 1, 1, 0, -1, 1, 1],
        [-1, 1, -1, 1, 0, 1, 0, 1],
    )
    assert z["paths"] == [1] * 8
    assert z["induced"] == 2 and z["recovered"] == 1
    assert z["new_losses"] == z["new_wins"] == 2
    assert z["lost_previously_correct"] == 1
    assert z["initial_errors"] == 4 and z["previously_wrong_now_right"] == 2
    assert z["after_ties"] == 2
    assert z["clean"] == z["live"] == z["after"] == 4


def test_origins_precede_multiplication_and_worker_gates_are_local():
    x = np.zeros((96, 2, 2, 2))
    y = x + 1
    z = x + 3
    moved = x + 2
    moved[1::3, 0, 1, 0] += 1
    assert not d.transfer(x, y, z, moved, "82")["matched"]
    assert d.transfer(x, y, z, moved, "58")["matched"]
    assert not d.transfer(x, y, z, moved, "pair")["matched"]
    b = d.starting(x, y, z, moved)
    np.testing.assert_array_equal(b["act"][..., 0], y[..., 0])
    np.testing.assert_array_equal(b["up"][..., 0], x[..., 0])
    assert b["direct"] is z and b["attention"] is moved


def test_rounding_or_pairing_errors_cannot_hide_in_the_product():
    a = np.ones((64, 2, 2), dtype=float)
    target = {"inputs": a * 2, "product": np.full((64, 2), 4.0)}
    d.changed(target, a, a)
    target["inputs"][5, 1] = [1, 4]
    with pytest.raises(ValueError, match="BF16"):
        d.changed(target, a, a)
    target["inputs"][5, 1] = [2, 2]
    target["product"][5, 1] = 3.0
    with pytest.raises(ValueError, match="BF16"):
        d.changed(target, a, a)


def test_rival_is_absolute_and_nulls_must_be_beaten_individually():
    x = np.ones(96)
    cases = np.stack([x, x * 0, x * 0, x * 0, x * 0])
    assert fx.judge(cases, True, row=True)["verdict"]["pos"]
    assert not fx.judge(cases, True, rival=-x)["verdict"]["pos"]
    cases[3] = -x
    assert not fx.judge(cases, True, row=True)["verdict"]["pos"]
    assert not fx.judge(cases, False)["verdict"]["pos"]
    # 22 clean votes pass the older family but not this larger one.
    a = np.zeros_like(x)
    a[::4] = 1
    a[:8] = 0
    assert fx.e.sign(a)["pass"] and not fx.e.sign(a, p.FAMILY)["pass"]


def test_four_route_bit_assignments_and_exact_test_count(monkeypatch):
    def fake(jobs, i, *keys):
        if keys[-1] == "gram":
            return np.broadcast_to(np.eye(3), (96, 2, 3, 3))
        if keys[-1] in ("operands", "direct", "attention", "pulse"):
            return np.ones((96, 2, 2, 3))
        if keys[-1] == "inputs":
            return np.ones((96, 2, 2, 2))
        if keys[-1] == "product":
            return np.ones((96, 2, 2))
        raise AssertionError(keys)

    def scores(self, *keys):
        z = np.zeros((96, 7))
        if keys[0] == "native":
            z[:, 0] = 15
        if keys[0] == "repair" and keys[-1] == "logits":
            arm = keys[2]
            if arm in p.EDGES:
                z[:, 0] = int(arm[1]) + 4 * int(arm[3])
        return z

    monkeypatch.setattr(d, "read", fake)
    monkeypatch.setattr(fx.Frame, "scores", scores)
    frame, values = fx.Frame([], 0, None, True).run()
    assert report.oak.tally(frame) * 24 == 78432
    for j, x in enumerate([1, 2, 4, 8]):
        np.testing.assert_array_equal(values[f"share.{j}.S"], np.full(96, x))
    flags = report.passing([frame] * 4)
    both = {c: {k: dict(v) for k, v in flags.items()} for c in report.CUES}
    for cue in report.CUES:
        for start in d.SIDE:
            for donor in d.SIDE:
                negative = (cue == "first") == (start == "self")
                both[cue][start + ".82." + donor + ".P"] = {
                    "pos": not negative,
                    "neg": negative,
                }
        for arm in ("z0m0", "z3m3", "z1m0"):
            for m in ("margin", "win"):
                both[cue][arm + "." + m]["pos"] = True
    result = report.verdict(both)
    assert result["starts"]["82.P"]["negative_first"]
    assert not result["starts"]["82.P"]["positive_first"]
    assert result["repair"]["last"]["both"] == ["z1m0"]
    both["last"]["other.82.other.P"]["neg"] = False
    assert not report.verdict(both)["starts"]["82.P"]["negative_first"]


def test_ceiling_flags_too_few_errors_or_no_room_in_one_block():
    clean = np.ones(96)
    live = clean.copy()
    live[::4] = 0
    live[0] = 1
    assert fx.opportunity(clean, live)["any"]["possible"]
    clean[4] = 0
    cap = fx.opportunity(clean, live)
    assert cap["any"]["errors"] == 23
    assert cap["induced"]["errors"] == 22
    assert not cap["induced"]["possible"]
    live[:24] = 1
    live[24:] = 0
    assert not fx.opportunity(clean, live)["any"]["possible"]
