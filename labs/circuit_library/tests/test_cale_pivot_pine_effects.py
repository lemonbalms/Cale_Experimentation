"""Score, intervention geometry, and conditional result regressions."""

import numpy as np
import pytest

from experiments.cale import pivot_pine as p
from experiments.cale import pivot_pine_data as d
from experiments.cale import pivot_pine_report as r


def test_opportunity_uses_the_current_family_and_all_four_blocks():
    clean = np.ones(96)
    live = clean.copy()
    live.reshape(4, 24)[:, :5] = 0
    live[5] = -1
    assert not r.fx.opportunity(clean, live, family=p.FAMILY)["any"]["possible"]
    live[6] = -1
    assert r.fx.opportunity(clean, live, family=p.FAMILY)["any"]["possible"]
    assert not r.fx.opportunity(clean, live)["any"]["possible"]
    live[-24:] = 1
    live[7:15] = -1
    assert not r.fx.opportunity(clean, live, family=p.FAMILY)["any"]["possible"]


def test_letter_scores_preserve_ties_and_an_unrelated_strongest_rival():
    x = np.tile([7.0, 1.0, 8.0, 2.0, 6.0, 34.0, 32.0, 8.0, 7.0], (4, 1))
    x[1, 2] = 7
    x[1, 7] = 7
    x[2, 5:] = [705, 34, 9, 8]
    x[3, 4:] = [10, 49, 34, 10, 8]
    np.testing.assert_array_equal(
        d.margin(x, np.array([34, 32, 32, 49])), [1, 0, -2, 2]
    )
    f = np.tile([48, 48, 48, 49], 16)
    d.check_scores([np.tile(x, (16, 1))], f)
    x[0, 5] = 32
    with pytest.raises(ValueError, match="rank"):
        d.check_scores([np.tile(x, (16, 1))], f)


def test_write_orthogonalization_and_projection_must_reconstruct_joint_norms():
    basis = np.array([[6.0, 0.0, 0.0], [0.0, 2.0, 3.0], [0.0, -3.0, 1.0]])
    gram = basis @ basis.T
    stats = np.array([[6.0, 1.0, np.linalg.norm(basis.sum(0)), np.sqrt(14)]])
    d.validate_moments(stats, gram[None])
    for k in range(4):
        changed = stats.copy()
        changed[:, k] += 0.01
        with pytest.raises(ValueError, match="decomposition"):
            d.validate_moments(changed, gram[None])


def test_realized_axis_sign_and_input_size_are_both_checked():
    gram = np.broadcast_to(np.diag([9.0, 4.0, 16.0]), (64, 3, 3))
    row = {
        "rounding": np.tile([3.0, 0.0, -3.0], (64, 1)),
        "gram": np.broadcast_to(np.eye(3) * 9, (64, 3, 3)).tolist(),
    }
    a = np.full(64, -3.0)
    d.validate_movement(row, "axis", gram, a)
    with pytest.raises(ValueError, match="movement"):
        d.validate_movement(row, "axis", gram, -a)
    with pytest.raises(ValueError, match="movement"):
        d.validate_movement(row, "write", gram, a)


def test_crossing_does_not_count_a_mismatched_reverse_control_as_replication():
    def branch():
        return {
            "output": np.zeros((64, 9)),
            "gram": np.zeros((64, 3, 3)),
            **{
                k: {s: np.zeros((64, 9)) for s in p.SENSES}
                for k in ("input_null", "output_null")
            },
        }

    panel = {
        mode: {k: {"paths": {q: branch() for q in p.BRANCHES}} for k in p.SUBSETS}
        for mode in p.CONTEXTS
    }
    d.reciprocal(panel)
    panel["insert"]["axis"]["paths"]["mlp"]["output_null"]["minus"][33, 1] = 1
    with pytest.raises(ValueError, match="reciprocal control"):
        d.reciprocal(panel)
    panel["restore"]["axis"]["paths"]["mlp"]["output_null"]["minus"][32, 1] = 1
    d.reciprocal(panel)


def test_no_averaging_away_an_unmatched_rotation_or_a_wrong_sign():
    settings = {
        "transfer": True,
        "input": {"matched": True},
        "output": {"sum": {"matched": False}, "mlp": {"matched": True}},
    }
    assert r.gated(True, settings, "mlp") and not r.gated(True, settings, "sum")
    assert not r.gated(False, settings, "mlp")
    settings["transfer"] = False
    assert not r.gated(True, settings, "mlp")
    flags = {
        f"{mode}.{k}.{q}": {
            field: {"neg": mode == "insert", "pos": mode == "restore"}
            for field in ("margin", "win")
        }
        for k in p.SUBSETS
        for q in p.BRANCHES
        for mode in p.CONTEXTS
    }
    flags["restore.axis.mlp"]["win"]["pos"] = False
    result = r.both(flags, "natural")
    assert "axis" not in result["win"]["mlp"] and "axis" in result["margin"]["mlp"]
    assert "axis" in result["win"]["both"]


def test_zero_controls_and_off_axis_ties_do_not_create_evidence():
    a = np.ones(96)
    b = r.signed({"win": a}, {"win": a + 1}, {"same": {"win": a - 1}}, True)
    assert not b["win"]["verdict"]["pos"]
    assert b["win"]["tests"]["pos.same"]["for"] == 0


def test_inventory_and_path_counts_in_synthetic_frames(monkeypatch):
    scores = np.tile([3.0, 1.0, 4.0, 0.0, 2.0, 34.0, 32.0, 4.0, 3.0], (96, 2, 1))

    def read(jobs, i, *keys):
        if keys[-1] == "projection":
            return np.broadcast_to([4, 5, 6, 7], (96, 2, 4))
        if keys[-1] == "gram":
            return np.broadcast_to(np.eye(3), (96, 2, 3, 3))
        return scores

    monkeypatch.setattr(d, "read", read)
    gram = {
        "input": {"matched": True},
        "transfer": True,
        "output": {r: {"matched": True} for r in p.BRANCHES},
    }
    count = 0
    for dose, letter in p.TARGETS:
        geometry = {m + "." + x: gram for m in p.CONTEXTS for x in p.variants(dose)}
        raw, _, traces = r.frame(
            [],
            1,
            dose,
            letter,
            geometry,
            np.broadcast_to([32, 34], (96, 2)),
            {"baseline": {"eligible": True}, "pulse": {"matched": True}},
        )
        count += r.oak.tally(raw)
        panel = r.summarize([raw] * 4, [traces] * 4)
        assert panel["arms"]["restore.axis.both"]["same_as_clean"] == 384
        assert panel["initial_wins"] == (384 if letter == "C" else 0)
    assert 24 * count == 63360
