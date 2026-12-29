import numpy as np
import pytest

from experiments.cale import flank_baseline as b
from experiments.cale import flank_data as data
from experiments.cale import flank_plan as p
from experiments.cale import flank_repeat as pilot
from experiments.cale import flank_stats as s
from experiments.cale import lookup_report as r
from experiments.cale import preflight


def test_screening_keeps_every_rejected_design_and_first_success():
    old = b.choose()
    assert old == preflight.read(p.ROOT / "flank-selection.json")
    assert old["selected"] is None
    a = pilot.choose()
    assert a["grades"]["notice"]["pass"] is False
    assert a["selected"] == p.FORM == "edge"
    assert a["grades"]["given"]["tracked"] > a["grades"]["edge"]["tracked"]
    assert p.check_selection() == 8208


def test_donor_order_never_changes_queried_digit_or_label():
    for seed, name in p.SEEDS.items():
        assert p.verify(p.ROOT / name) == seed
        rows = p.generate(seed)
        y = b.labels(rows)
        assert np.array_equal(y[2], y[0])
        for i, a in enumerate(rows):
            target = a["list"][-1 if a["suffix"] else 0]
            sites = p.sites(a)
            for d, mask in p.MASKS.items():
                q = rows[i ^ mask]
                assert q["question"] == a["question"]
                assert q["prompt_gold"] == a["prompt_gold"]
                assert (
                    q["letters"][q["options"].index(target)] == "ABCD"[q["prompt_gold"]]
                )
                assert p.sites(q) == sites
                assert (q["mask"] & 4 == a["mask"] & 4) == (d == "same")
                assert q["options"].index(target) != a["options"].index(target)
            m = rows[i ^ 4]
            assert m["options"] == a["options"]
            assert m["letters"] != a["letters"]


def test_paired_contrasts_recover_known_effects_without_mixing_slots():
    seq = np.arange(16)
    shape = (96, 2, 16)
    c = seq & 1
    rx = (seq >> 2) & 1
    g = np.arange(2)[:, None]
    offset = 3 * (seq & 2) + 17 * (seq & 8) + np.arange(96)[:, None, None]
    pair = [
        np.broadcast_to(offset + 11 * c + 2 * rx - 5 * g * (rx ^ d), shape)
        for d in (0, 1)
    ]
    for key, expected, n in (
        ("source", 5, 8),
        ("receiver", 2, 16),
        ("aligned", 11, 8),
        ("neither", 11, 8),
    ):
        delta = s.contrast(pair, key)
        assert delta.size == 96 * n and (delta == expected).all()
    with pytest.raises(ValueError):
        s.contrast(pair, "bad")


def test_block_bootstrap_agrees_with_original_and_rejects_one_failed_stratum():
    x = np.random.default_rng(1).normal(size=r.DIMS) + 1
    x[:, 1, 7] = 0
    x[0:24, 0, 0] = -0.125
    bound = s.Bounds()
    a = bound(x)
    q = r.bound(x)
    assert a["passing"] == q["passing"] == 30
    assert not a["pass"] and a["failed"] == [0, 23]
    for k in ("mean", "lower", "panel"):
        assert a[k] == pytest.approx(q[k], abs=1e-7)
    assert a == bound(x)
    f = np.zeros((5, 96, 2, 4))
    z = s.direction(bound, f, "choice", True)
    assert not z["pass"] and z["equivalence"]["pass"]
    f[0] = 0.05
    assert not s.direction(bound, f, "choice", True)["equivalence"]["pass"]


def test_true_label_count_does_not_score_ties_or_conditional_reversal_as_whole():
    rows = p.generate(next(iter(p.SEEDS)))
    y = b.labels(rows)
    base = np.eye(4)[y[0]]
    rival = np.eye(4)[y[1]]
    x = {"base": base.copy()}
    x["base"][0, 0, 0, :] = 0
    for key in (*p.SITES, "other"):
        x["same." + key + ".live"] = rival if key in ("tag", "digits") else base
    q = data.wins(x, y, "same", "live", 19)
    assert q["counts"]["recovered"] == q["counts"]["double"] == 1535
    assert q["counts"]["recovered_full"] == 1534
    x["same.both.live"] = rival
    assert not data.wins(x, y, "same", "live", 19)["strong_retention"]


def test_unrelated_source_change_matches_donor_symmetry_and_zero_future_gap():
    from experiments.cale import flank_exposure as exposure
    from experiments.cale import lab_plan

    assert exposure.SIGNATURE == lab_plan.digest(exposure.PLAN)
    assert exposure.PLAN == preflight.read(p.ROOT / "flank-exposure-plan.json")
    x, y, gaps, refs = data.gather("202", 19)
    assert len(refs) == 6
    assert gaps.shape == (96, 2, 16, 3, 2)
    assert not gaps[:, 0].any()
    assert np.array_equal(gaps[..., 0], gaps[..., 0][:, :, np.arange(16) ^ 4])
    for site in p.SITES:
        measured = exposure.outcome(x, y, "live", site)
        assert measured["score"].shape == (96, 16)
        assert (measured["switch"] <= measured["any"]).all()


def test_ties_and_other_letters_do_not_create_target_vs_rival_switches():
    from experiments.cale import flank_exposure as exposure

    target = np.zeros(r.DIMS, dtype=int)
    rival = 1 - target
    a = np.eye(4)[target]
    v = a.copy()
    v[:, 1, 0] = 0
    v[:, 1, 1] = np.eye(4)[1]
    v[:, 1, 2] = np.eye(4)[2]
    x = {"same.tag.live": a, "cross.tag.live": v}
    q = exposure.outcome(x, (target, rival, target), "live", "tag")
    assert q["switch"].sum() == 96 and q["any"].sum() == 288
    v[:, 0, 0] = 0
    with pytest.raises(ValueError, match="unexpected g=0"):
        exposure.outcome(x, (target, rival, target), "live", "tag")
