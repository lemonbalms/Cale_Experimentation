"""Test complete vocabulary changes, paired evidence and common support."""

import numpy as np
import pytest

from experiments.cale import pivot_yew as p
from experiments.cale import pivot_yew_data as d
from experiments.cale import pivot_yew_effects as e
from experiments.cale import pivot_yew_report as r


def test_interaction_at_a_fixed_rival_is_distinct_from_rank_change():
    # The runner-up can change even if the A-C contrast stays fixed.
    base = np.array([[7, 3, 6, 0, 1, 32, 34, 7, 6]], float)
    other = np.array([[7, 3, 6, 0, 1, 128, 32, 8, 7]], float)
    raw = dict.fromkeys((*p.BRANCHES, "add"), base)
    raw["both"] = other
    original = np.array([-1.0])
    _, v, _ = e.effects(original, original, base, raw, np.array([34]), "C")
    assert v["interaction"][0] == 0 and v["competition"][0] == -1


def test_full_vocabulary_addition_cannot_be_replaced_with_top_two_arithmetic():
    a = np.tile([1.0, 9.0, 5.0, 4.0, 2.0, 33.0, 34.0, 9.0, 5.0], (64, 1))
    b = a.copy()
    b[:, 0] = 5
    start = a.copy()
    vals = {"sum": a, "mlp": b, "both": a, "add": b}
    d.addition(start, vals)
    vals["add"] = a
    with pytest.raises(ValueError, match="sum of changes"):
        d.addition(start, vals)


def test_require_true_loss_neither_branch_and_strict_joint_win():
    original = np.array([1, 1, 1, 1, 1, 0, 1])
    start = np.array([0, -1, -1, 0, -1, -1, 1])
    y = e.events(
        original,
        start,
        {
            "sum": np.array([0, 0, 0, 0, 1, 0, 0]),
            "mlp": np.zeros(7),
            "both": np.array([1, 1, 0, 0, 1, 1, 1]),
            "add": np.array([1, 0, 1, 0, 1, 1, 0]),
        },
    )
    assert y["neither"] == 4 and y["joint_only"] == 2
    assert (
        y["also_add"] == y["joint_not_add"] == y["add_not_joint"] == y["both_miss"] == 1
    )
    assert y["changed"] == 3 and y["arms"]["both"]["recovered"] == 3


def test_common_support_weights_are_symmetric_and_unmatched_bins_are_excluded():
    a = {
        (4, 1): [[0, 4.5, 2.2]] * 2,
        (1, 1): [[1, 1.1, 2.5]],
        (9, 1): [[0, 9, 2.1]] * 8,
    }
    c = {(4, 1): [[1, 4.2, 2.1]] * 4, (1, 1): [[0, 1.4, 2.5]]}
    v = e.match({"A": a, "C": c})
    assert v["n"] == 3 and v["sparse"] and v["eligible"] == {"A": 11, "C": 5}
    assert v["gap"][0] == pytest.approx(1 / 3)
    assert "gap" not in e.match({"A": a, "C": {}})


def test_pre_intervention_matching_rejects_ties_and_non_peer_winners():
    origin = np.zeros((5, 9))
    origin[:, 5] = 32
    origin[:, 7] = 1
    origin[1, 7] = 0
    origin[2, 5] = 35
    v = e.strata(
        np.array([1, 1, 1, 0, 1]),
        np.array([-2.4, -2, -2, -2, -2.1]),
        origin,
        np.array([1, 1, 1, 1, 0]),
        np.array([-35, 35, 35, 35, -36]),
        "C",
        "axis",
    )
    assert v == {(2, 17): [[1, 2.4, 35]], (2, 18): [[0, 2.1, 36]]}


def test_joint_tests_require_every_path_gate_and_at_least_twenty_votes():
    zero = np.zeros(96)
    shift = np.tile([1] * 5 + [0] * 19, 4)
    margins = {"sum": zero, "mlp": zero, "both": shift, "add": zero}
    rivals = {
        k: dict.fromkeys(("in+", "in-", "out+", "out-"), zero) for k in p.BRANCHES
    }
    ok = dict.fromkeys(p.BRANCHES, True)

    def judge():
        return e.compare(zero, margins, rivals, ok)

    rec = judge()
    assert rec["over_add"]["win"]["verdict"]["pos"]
    ok["sum"] = False
    assert not judge()["over_add"]["win"]["valid"]
    assert judge()["both"]["win"]["valid"]
    shift[0] = 0
    assert not judge()["both"]["win"]["verdict"]["pos"]
    assert e.pine.oak.tally(rec) * 24 * 2 * 2 * 2 == 13824


def test_insert_uses_receiver_and_restore_uses_peer(monkeypatch):
    native = np.zeros((96, 2, 9))
    native[:, 0] = [5, 0, 1, 0, 0, 32, 34, 5, 1]
    native[:, 1] = [1, 0, 5, 0, 0, 34, 32, 5, 1]
    monkeypatch.setattr(d, "read", lambda *args: native[:, ::-1])
    ctx = (
        native,
        np.broadcast_to([32, 34], (96, 2)),
        np.broadcast_to([-36, 36], (96, 2)),
        {"valid": dict.fromkeys(p.BRANCHES, True)},
    )
    for letter in "AC":
        frame, values, _ = e.frame([], 1, "axis", letter, ctx)
        total = r.summarize([frame] * 4)
        assert total["restore.native"]["arms"]["both"]["recovered"] == 384
        assert total["insert.native"]["arms"]["both"]["after"] == 0
        assert np.all(values["restore.native.both.margin"] == 8)
        assert np.all(values["insert.native.both.margin"] == -8)
        group = e.old.combine([frame["comparisons"]] * 4)
        panels = r.replication([group] * 3)
        assert not r.cross(panels)["win"]  # Equal rotation controls veto the effect.
