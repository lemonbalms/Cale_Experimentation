"""Falsify a purported third-letter route with donor copying and false controls."""

import numpy as np
import pytest

from experiments.cale import recombine_data as d
from experiments.cale import recombine_plan as p
from experiments.cale import recombine_report as r


def fixture():
    y = np.asarray(p.predictions(p.generate(280340))["original"] * 2).reshape(d.SHAPE)
    gold = {
        k: y[..., np.arange(8) ^ mask]
        for k, mask in (("original", 0), ("swapped", 3), ("reversed", 4), ("cross", 7))
    }
    base = np.eye(4)[y]
    trials = {}
    for mode in p.MODES:
        donor, side = mode.split("-")
        x = dict.fromkeys(p.KEYS, base)
        mask = 0 if donor == "cue" else (1 if side == "left" else 2)
        other = 0 if donor == "cue" else 3 ^ mask
        for layout in p.LAYOUTS:
            for arm in ("edit", "keep", "near", "rescue", "block.n0", "block.n1"):
                x[r.previous.key(layout, arm)] = base[..., np.arange(8) ^ mask, :]
            x[r.previous.key(layout, "other")] = base[..., np.arange(8) ^ other, :]
        trials[mode] = x
    return trials, gold


def test_only_third_letter_passes_with_full_path_and_control_replays():
    trials, gold = fixture()
    out = r.assess(trials, "live", gold)
    assert len(out["tests"]) == 112
    assert all(out["placements"].values())
    row = out["modes"]["queried.cross"]
    assert row["arms"]["base"]["swapped_minus_original"] == -1
    assert row["arms"]["edit"]["swapped_minus_original"] == 1
    assert row["switch_both"] == 3072
    assert row["switch"] == row["switch_restored"] == row["switch_kept"] == 3072
    for arm, answer in (
        ("donor", "cross"),
        ("edit", "swapped"),
        ("reference", "swapped"),
        ("block", "original"),
    ):
        assert row["arms"][arm]["choices"][answer] == 3072
    assert row["arms"]["edit"]["predicted_on_valid"] == row["valid"] == 3072


def test_copy_or_reversing_query_cannot_masquerade_as_recombination():
    trials, gold = fixture()
    samples = r.prepare(trials, "fixed", gold)
    for key in ("cross", "reversed", "original"):
        samples["queried.cross.edit"] = np.eye(4)[gold[key]]
        terms = r.contrasts(samples, gold)
        assert np.all(terms["cross.primary.favors_swap.choice"] == -1)
        assert np.all(terms["cross.primary.reference.base.choice"] == 0)
        assert np.all(terms["aligned.primary.favors_swap.choice"] == 1)
    samples["queried.cross.edit"] = np.zeros_like(samples["base"])
    row = r.summary(samples, gold)["queried.cross"]
    assert row["arms"]["edit"]["choices"]["ties"] == 3072
    assert row["switch"] == 0


def test_block_needs_original_win_beyond_defeating_the_swapped_letter():
    trials, gold = fixture()
    samples = r.prepare(trials, "lock_fixed", gold)
    samples["queried.cross.block"] = 2 * np.eye(4)[gold["reversed"]]
    terms = r.contrasts(samples, gold)
    assert np.all(terms["cross.path.original_after_block.margin"] == -2)
    assert np.all(terms["cross.path.original_after_block.choice"] == -1)
    # Target margin -2 on block vs -1 on base, +1 on edit. Only one unit closer.
    assert np.all(terms["cross.path.block.edit.margin"] == 1)
    assert np.all(terms["cross.path.block.edit.choice"] == 0)


def test_exact_homologous_control_and_strong_preservation_in_every_cell():
    trials, gold = fixture()
    samples = r.prepare(trials, "live", gold)
    changed = samples["other.cross.edit"].copy()
    changed[:10, 2, 7] = np.eye(4)[gold["swapped"][:10, 2, 7]]
    samples["other.cross.edit"] = changed
    record = r.summary(samples, gold)["other.cross"]
    assert record["arms"]["edit"]["predicted"] == 3062
    assert record["arms"]["edit"]["minimum_fraction"] == 86 / 96
    assert not record["retention"]
    trials["aligned-right"]["lock.other.fixed"] = samples["base"]
    with pytest.raises(ValueError, match="homologous drift"):
        r.prepare(trials, "lock_fixed", gold)


def test_placement_averages_are_paired_and_restore_input_cell_order():
    _, gold = fixture()
    y = gold["original"]
    x = np.where(y < 2, 2.0, -1.0)
    cells = np.broadcast_to(np.arange(32).reshape(4, 8), y.shape).astype(float)
    out = r.placements({"split": x, "identity": cells}, y)
    assert out["identity"]["cells"] == cells[0].tolist()
    assert out["split"]["pooled"]["mean"] == 0.5
    assert out["split"]["left"]["pass"]
    assert not out["split"]["right"]["pass"]
    assert out["split"]["positive"] == 16
    y[3, 0, 0] = 2
    with pytest.raises(ValueError, match="mixed queried"):
        r.placements({"split": x}, y)


def test_rotation_or_identical_cue_effect_blocks_a_route_and_no_locked_rescue():
    trials, gold = fixture()
    for side in p.SIDES:
        trial = trials["cross-" + side]
        trial["live.keep.n1.fixed"] = trial["live.keep.fixed"]
    out = r.assess(trials, "fixed", gold)
    flags = out["placements"]
    assert flags["transfer"] and not flags["cross.path"] and not flags["route"]
    assert not out["tests"]["cross.path.keep_edit.keep.n1.choice"]["pooled"]["pass"]
    ok = dict.fromkeys(flags, True)
    groups = {
        g: {"layouts": {layout: {"placements": ok} for layout in p.LAYOUTS}}
        for g in p.COHORTS
    }
    groups["209"]["layouts"]["fixed"] = out
    assert not r.joint(groups, ("live", "fixed"), "placements")["route"]
    assert r.joint(groups, ("lock", "lock_fixed"), "placements")["route"]
    samples = r.prepare(trials, "live", gold)
    samples["queried.cue.edit"] = samples["queried.cross.edit"]
    terms = r.contrasts(samples, gold)
    assert not terms["cross.primary.reference.cue.margin"].any()
    assert not terms["aligned.primary.exceeds.cue.choice"].any()
    assert np.all(terms["preserve.queried.cue.choice"] == -1)


def test_uses_natural_single_swap_scores_even_if_full_swap_selects_same_letter():
    trials, gold = fixture()
    z = trials["cross-left"]["base"]
    mask = np.arange(8)[None, None, :, None]
    different = z * (1 + mask)
    for item in trials.values():
        item["base"] = different
    samples = r.prepare(trials, "live", gold)
    assert samples["queried.reference"][0, 0, 0].max() == 2
    assert samples["queried.reference"][0, 0, 4].max() == 7
    assert samples["other.reference"][0, 0, 0].max() == 3
    assert samples["other.reference"][0, 0, 4].max() == 6
    assert np.array_equal(d.WIN(samples["queried.reference"]), gold["swapped"])
    assert np.array_equal(d.WIN(samples["other.reference"]), gold["original"])


def test_native_failure_prevents_reading_intervention_scores(monkeypatch):
    native = {"208": {"pass": True}, "209": {"pass": False}}
    monkeypatch.setattr(r.preflight, "read", lambda _: native)
    monkeypatch.setattr(d, "native", lambda: native)
    monkeypatch.setattr(r, "cohort", lambda *_: pytest.fail("premature scoring"))
    with pytest.raises(ValueError, match="native gate"):
        r.build()


def test_same_receiver_must_pass_every_stage_and_both_layouts():
    from experiments.cale import recombine_joint as j

    trials, gold = fixture()
    y = gold["original"]
    _, live = j.paired(trials, "live", gold)
    assert live.all()
    z = r.prepare(trials, "fixed", gold)
    for index, arm in enumerate(
        (
            "queried.cross.edit",
            "queried.cross.keep",
            "queried.aligned.block",
            "other.cue.edit",
        )
    ):
        z[arm] = z[arm].copy()
        z[arm][index, 0, 0] = 0
    _, steps = j.collect(z, gold)
    assert j.counts(live & steps, y)["all"]["remaining"] == [
        3072,
        3071,
        3071,
        3070,
        3069,
        3068,
    ]
    assert j.counts(steps, y)["left"]["total"] == 1536
    live[:, 4, 0, 0] = False
    assert j.counts(live & steps, y)["all"]["remaining"][-1] == 3067


def test_incorrect_real_cross_donor_removes_the_paired_receiver_at_stage_three():
    from experiments.cale import recombine_joint as j

    trials, gold = fixture()
    z = r.prepare(trials, "fixed", gold)
    z["base"] = z["base"].copy()
    z["base"][0, 0, 7] = 0
    _, steps = j.collect(z, gold)
    assert steps[:, 0, 0, 0].tolist() == [True, True, False, False, False, False]
    assert j.counts(steps, gold["original"])["all"]["remaining"][:3] == [
        3071,
        3071,
        3070,
    ]
    with pytest.raises(ValueError, match="answer identity"):
        j.collect(z, gold | {"cross": gold["swapped"]})


def test_exact_natural_relabelling_has_no_excess_canonical_choice():
    from experiments.cale import recombine_order as ordinal

    trials, gold = fixture()
    slots = np.asarray([r["slot"] for r in p.generate(280340)] * 2).reshape(d.SHAPE)
    scores = r.prepare(trials, "live", gold)
    terms, counts = ordinal.contrasts(scores, slots, gold)
    assert len(terms) == 40 and all(np.max(abs(v)) == 0 for v in terms.values())
    assert sum(c["total"] for c in counts["cross"]) == 3072
    for name in r.CHANGED:
        for arm in ("keep", "edit"):
            scores[f"queried.{name}.{arm}"] = np.where(
                (slots < 2)[..., None],
                np.eye(4)[slots],
                scores[f"queried.{name}.{arm}"],
            )
    terms, _ = ordinal.contrasts(scores, slots, gold)
    assert all(np.all(v > 0) for v in terms.values())
    assert all(
        ordinal.decision(
            ordinal.summarize(
                {
                    k + "." + layout: v
                    for layout in ordinal.LAYOUTS
                    for k, v in terms.items()
                },
                True,
            )
        ).values()
    )
    scores["queried.reference"] = scores["base"]
    with pytest.raises(ValueError, match="wrong native peer"):
        ordinal.contrasts(scores, slots, gold)


def test_short_panel_and_incomplete_results_cannot_confirm_an_order_effect():
    from experiments.cale import recombine_order as ordinal

    with pytest.raises(ValueError, match="confirmation"):
        ordinal.summarize({"x": np.ones(48)}, True)
    with pytest.raises(ValueError, match="incomplete"):
        ordinal.decision({})
    assert not ordinal.summarize({"x": np.r_[np.ones(72), np.zeros(24)]}, True)["x"][
        "passed"
    ]
