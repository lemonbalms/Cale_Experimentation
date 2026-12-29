"""A truth-changing donor and a plausible displacement are distinct controls."""

import numpy as np
import pytest

from experiments.cale import match_data as data
from experiments.cale import match_plan as plan
from experiments.cale import match_report as report


def fixture():
    truth = np.zeros((96, 2, 16), dtype=int)
    rival = truth + 1
    base = np.eye(4)[truth]
    donor = np.eye(4)[rival]
    x = dict.fromkeys(plan.KEYS, base)
    x["donor"] = donor
    for layout in plan.LAYOUTS:
        for arm in ("edit", "keep", "rescue", "block.n0", "block.n1", "near"):
            x[data.key(layout, arm)] = donor
    return x, (truth, rival, rival)


def test_controls_and_target_reconstruction_are_co_required():
    x, y = fixture()
    data.validate(x, "letter")
    summary, signals = report.summarize(x, y, "live", True)
    assert summary["both_correct"] == summary["arms"]["edit"]["donor_exact"] == 3072
    for metric in report.METRICS:
        terms = report.contrasts(signals, metric, True)
        assert all((a > 0).all() for a in terms.values())
    signals["keep.n1"] = signals["keep"]
    assert not report.contrasts(signals, "choice", True)[
        "path.keep_donor.keep.n1"
    ].any()


def test_rejects_restoration_drift_and_unread_inputs():
    x, _ = fixture()
    with pytest.raises(ValueError, match="future leak"):
        data.validate(x, "outside")
    x["lock.revert.fixed"] = x["donor"]
    with pytest.raises(ValueError, match="incomplete replay"):
        data.validate(x, "number")


def test_ties_and_third_choices_are_not_rival_switches():
    x, y = fixture()
    a = x["donor"].copy()
    a[0, 0, 0] = [1, 1, 0, 0]
    a[0, 0, 1] = [0, 0, 1, 0]
    x["live.edit"] = a
    summary, signals = report.summarize(x, y, "live", True)
    assert summary["arms"]["edit"]["ties"] == 1
    assert summary["arms"]["edit"]["base_to_rival"] == 3070
    assert not signals["edit"]["choice"][0, 0, :2].any()
    assert report.distance(signals["edit"], signals["donor"], "choice").sum() == 2


def test_retention_is_checked_in_every_cell():
    x, (truth, rival, _) = fixture()
    a = x["base"].copy()
    a[:10, 0, 0] = [0, 1, 0, 0]
    x["live.edit"] = a
    x["donor"] = x["base"]
    summary, _ = report.summarize(x, (truth, rival, truth), "live", False)
    assert summary["arms"]["edit"]["truth"] == 3062
    assert not summary["retention"]


def test_pooled_result_cannot_imply_both_placements():
    delta = np.ones((96, 2, 16))
    delta[:, 1] = -0.25
    term = report.tests({"cross": delta})["cross"]
    assert term["pooled"]["pass"] and term["front"]["pass"]
    assert not term["back"]["pass"] and term["positive"] == 16


def test_batched_bootstrap_uses_paired_whole_lists():
    x = np.linspace(-1, 1, 96)
    lo = report.lower(np.stack([x, x * 0, x + 1], axis=1))
    ref = np.quantile(report.r.weights() @ x, 0.025 / 1024)
    np.testing.assert_allclose(lo, [ref, 0.0, ref + 1])
    with pytest.raises(ValueError, match="panel"):
        report.tests({"wrong": np.ones((3072, 1, 1))})


def test_zero_displacement_does_not_dilute_control_cosines():
    z = {"length": [[0, 1]], "cos": [[[0, 0.4]], [[0, -0.2]]]}
    assert data.cosines([z]) == {
        "tokens": 1,
        "mean": [0.4, -0.2],
        "max_abs": [0.4, 0.2],
    }
    z["length"] = [[0, 0]]
    assert data.cosines([z])["mean"] is None


def test_changed_truth_and_distractor_controls_are_distinct():
    rows = plan.generate(280320)
    y = plan.predictions(rows)
    assert y["winner"]["letter-tag"] == y["winner"]["number-digits"] == y["rival"]
    assert y["winner"]["pair-both"] == y["winner"]["outside-tag"] == y["truth"]
    assert y["winner"]["letter-digits"] == y["winner"]["number-tag"] == y["truth"]


def test_full_decision_distinguishes_pooled_route_and_specificity():
    samples, modes = {}, {}
    for mode in plan.MODES:
        donor, site = mode.split("-")
        changed = donor in report.CHANGED
        x, (truth, rival, _) = fixture()
        forecast = rival if changed else truth
        if not changed:
            x["donor"] = x["base"]
            x["live.edit"] = x["base"]
        elif site != "both" and (donor == "letter") != (site == "tag"):
            x["live.edit"] = x["base"]
        modes[mode], samples[mode] = report.summarize(
            x, (truth, rival, forecast), "live", changed
        )
    stats = report.analyze(samples)
    decisions = report.decision(stats, modes, report.VIEWS)
    assert decisions["letter-tag"]["strong_selective_route"]
    assert decisions["number-digits"]["beats_opposite"]
    assert not decisions["number-tag"]["route"]
    assert not decisions["letter-digits"]["beats_opposite"]
    modes["outside-tag"]["retention"] = False
    decisions = report.decision(stats, modes, report.VIEWS)
    assert decisions["letter-tag"]["route"]
    assert not decisions["letter-tag"]["strong_selective_route"]
    stats["letter-tag.path.keep_edit.keep.n1.margin"]["back"]["pass"] = False
    assert not report.decision(stats, modes, report.VIEWS)["letter-tag"]["route"]
    assert report.decision(stats, modes, ("pooled",))["letter-tag"]["route"]


def test_weak_replication_vetoes_unanimity():
    def group(a, b):
        return {
            "layouts": {
                k: {"pooled": {"letter-tag": {"route": v}}}
                for k, v in (("live", a), ("fixed", b))
            }
        }

    groups = {"206": group(True, True), "207": group(True, False)}
    assert not report.jointly(groups, ("live", "fixed"), "pooled")["letter-tag"][
        "route"
    ]
