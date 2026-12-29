"""Require intact eligibility and detect changes to the order, metric or paired comparator."""

import numpy as np
import pytest

from experiments.cale import preflight
from experiments.cale import single_data as d
from experiments.cale import single_plan as p
from experiments.cale import spacing_report as report


def test_intervention_never_includes_the_failure_task_or_its_mask():
    assert p.unique() == 9360
    for seed, name in p.SEEDS.items():
        assert p.verify(p.ROOT / name) == seed
        rows = p.generate(seed)
        wanted = d.select(rows, "path")
        challenge = d.select(rows, "failure")
        assert len(rows) == 3456 and len(wanted) == 1920 and len(challenge) == 1536
        assert set(wanted).isdisjoint(challenge)
        assert {rows[i]["mask"] for i in wanted} == {-1, 0, 1, 2, 4}
        for indices in challenge.reshape(48, 4, 8):
            items = [rows[i] for i in indices.ravel()]
            assert len({r["question"] for r in items}) == 1
            assert len({tuple(r["options"]) for r in items}) == 1
            for quartet in indices.T:
                assert len({rows[i]["letters"] for i in quartet}) == 1
                assert [rows[i]["mask"] for i in quartet] == [0, 1, 2, 3]
        for job in range(3):
            ids = d.identity(rows, {"seed": seed, "rules": p.SIGNED[seed]}, job)["ids"]
            assert len(ids) == 640 and all(uid.startswith("single-") for uid in ids)


def test_joint_loss_is_distinct_from_B_preference():
    y = np.broadcast_to([[3, 1], [3, 0], [3, 2], [2, 1]], d.FAIL)
    z = np.eye(4)[y]
    assert d.diagnostic(z, y)["verdict"] == {
        "baseline": True,
        "selectivity": False,
        "destination": False,
        "interaction": False,
    }
    z[:, 3, 0, 0] = np.eye(4)[0]
    v = d.diagnostic(z, y)
    assert v["verdict"]["selectivity"] and v["verdict"]["interaction"]
    assert v["d_to_b"] == 0 and not v["verdict"]["destination"]
    z[:, 3, 0, 0] = np.eye(4)[1]
    v = d.diagnostic(z, y)
    assert all(v["verdict"].values()) and v["d_to_b_singles_still_d"] == 96
    z[:, 0, 0, 0] = 0
    assert not any(d.diagnostic(z, y)["verdict"].values())
    with pytest.raises(ValueError):
        d.diagnostic(z, y[..., ::-1])


def test_a_clean_bracket_path_cannot_rescue_a_failed_site():
    y = np.broadcast_to([0, 1], d.SHAPE)
    original = np.eye(4)[y]
    peer = np.eye(4)[y[..., ::-1]]
    goal = {"lb", "lj", "b.keep", "s.block", "b.near", "s.near", "b.block0", "b.block1"}
    scores = {k: (peer if k in goal else original) for k in ("base", *p.ARMS)}
    terms, target = report.hypotheses(scores, y, p.FORMS)
    assert len(terms) == 248 and all(v.shape == (96,) for v in terms.values())
    verdict = report.decide(d.shared.tests(terms))
    assert all(
        verdict[k]["pass"] for k in ("94.b_site", "94.b_path", "95.b_site", "95.b_path")
    )
    assert not verdict["95.s_path"]["pass"]
    assert report.describe(target, y, p.FORMS)["95.1.0"]["chains"]["b"]["both"] == 768
    scores["b.n0"] = peer
    bad = report.decide(d.shared.tests(report.hypotheses(scores, y, p.FORMS)[0]))
    assert not bad["94.b_path"]["pass"] and not bad["94.b_path"]["failed"]
    assert not bad["94.b_site"]["pass"]


def test_equal_text_contrasts_compare_fusion_to_standard_neighbor_and_control():
    y = np.broadcast_to([0, 1], d.SHAPE)
    scores = {k: np.eye(4)[y] for k in ("base", *p.ARMS)}
    peer = np.eye(4)[y[..., ::-1]]
    for slot in (0, 1):
        scores["lb"][:, 2 + slot, :, slot] = peer[:, 2 + slot, :, slot]
    t, _ = report.hypotheses(scores, y, p.FORMS)
    for slot, other in ((1, 2), (2, 1)):
        for control in (0, other, 4):
            assert (t[f"fusion{slot}_up/choice.{control}"] == 2).all()
    scores["lb"][:, 4] = peer[:, 4]
    t, _ = report.hypotheses(scores, y, p.FORMS)
    assert (t["fusion2_up/choice.4"] == 0).all()


def test_previous_experiments_keep_their_failed_precondition():
    saved = preflight.read(p.ROOT / "spacing-native.json")
    for key, worst, paired in (("212", 71, 66), ("213", 65, 59)):
        assert saved[key]["cells"][4][6] == saved[key]["min_cell"] == worst
        assert saved[key]["min_pair"] == paired and not saved[key]["pass"]
        assert not (p.ROOT / ("spacing-" + key + "a") / "spacing-0.json").exists()


def test_two_measurements_of_the_same_visible_text_are_preserved():
    from experiments.cale import single_repeats as repeat

    saved = preflight.read(p.ROOT / "single-repeats.json")
    assert repeat.report() == saved
    for g, n in (("214", 35), ("215", 32)):
        group = saved[g]
        assert len(group["changed"]) == group["all"]["changed_winner"] == n
        assert group["all"]["n"] == 768
        assert all(
            a.startswith("single-") and b.startswith("failure-")
            for a, b in group["changed"]
        )


def test_example_has_four_identical_decoded_questions_and_only_joint_cut_changes_winner():
    from experiments.cale.tandem_report import WIN

    rows, z, _ = d.reference(p.ROOT, 280380)
    indices = [40, 48, 56, 64]
    assert len({rows[i]["question"] for i in indices}) == 1
    assert all(
        rows[i]["letters"] == "BDAC" and rows[i]["options"] == ["54", "32", "89", "64"]
        for i in indices
    )
    assert [rows[i]["mask"] for i in indices] == [0, 1, 2, 3]
    assert WIN(z[indices]).tolist() == [3, 3, 3, 1]
    assert z[40].tolist() == [14.5, 22.5, 16, 29.75]
    assert z[64].tolist() == [12.0625, 25, 15.125, 17.25]


def test_slot_order_and_interaction_contrasts_separate_three_known_effects():
    from experiments.cale import single_partition as q

    for k in range(3):
        z = 10 + q.COEFF[k][None] * 2
        r = q.separate(z)
        assert list(r["effects"].values()) == [4 if j == k else 0 for j in range(3)]
        assert r["max_error"] == 0
    with pytest.raises(ValueError):
        q.separate(np.ones((3, 4)))


def test_integer_labels_cross_both_orders_without_pooling_duplicated_rows():
    from experiments.cale import single_partition as q

    rows = [
        r for seed in p.COHORTS["214"] for r in p.generate(seed) if r["role"] == "path"
    ]
    y = d.labels(rows)
    z = {k: np.eye(4)[y] for k in ("lj", "lr", "lu", "lv", "lb", "l")}
    z["l"] = np.where((q.COEFF[2] == 1)[..., None], np.eye(4)[y[..., ::-1]], z["l"])
    result = q.compute(rows, z)
    for panel in result.values():
        assert panel["choice.L"]["pooled"]["effects"] == {
            "first_slot": 0,
            "descending": 0,
            "later_initial": 1,
        }
        assert all(
            row["effects"]["later_initial"] == 1
            for row in panel["choice.L"]["pairs"].values()
        )


def test_same_letter_contrast_reverses_order_on_the_second_slot():
    from experiments.cale import single_bracket as b

    scores = {
        k: {m: np.zeros(d.SHAPE) for m in ("margin", "choice")}
        for k in ("l", "lv", "lu")
    }
    x = scores["lu"]["margin"]
    x[:, :, :, 0, 0] = 3
    x[:, :, :, 0, 1] = 9
    x[:, :, :, 1, 0] = 4
    x[:, :, :, 1, 1] = 2
    terms = b.contrast(scores)
    assert len(terms) == 40
    assert (terms["94.same_lower/margin.l"] == 1).all()
    assert (terms["95.same_higher/margin.lv"] == 5).all()
    assert (terms["94.difference/margin.l"] == 3).all()


def test_shared_twenty_four_path_gate_stays_distinct_from_one_position_addition():
    audit = preflight.read(p.ROOT / "single-audit.json")
    assert audit["replicated"]["94.b_path"] and audit["replicated"]["95.b_site"]
    assert not audit["replicated"]["95.b_path"]
    secondary = preflight.read(p.ROOT / "single-bracket.json")
    for width in ("94", "95"):
        for claim in ("first", "second", "same_lower", "same_higher", "difference"):
            assert secondary["verdict"][width + "." + claim]
    for g, counts in (("214", (182, 176, 14)), ("215", (177, 169, 15))):
        panels = audit["studies"][g]["live"]["panels"]
        paths = panels["-1.1.0"]["chains"]
        assert (
            tuple(paths["b"][k] for k in ("switch", "both", "controls_too")) == counts
        )
        assert paths["s"]["both"] == 0

    def wins(form, slot, arm):
        return sum(
            panels[f"{form}.{slot}.{order}"]["scores"][arm]["peer"] for order in (0, 1)
        )

    assert [
        (wins(form, slot, "l"), wins(form, slot, "lu"))
        for form in ("-1", "95")
        for slot in (1, 2)
    ] == [(89, 379), (348, 309), (875, 1455), (1376, 1289)]
