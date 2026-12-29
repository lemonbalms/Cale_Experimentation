import itertools

from experiments.cale import spacing_inputs as s


def test_calibration_crosses_every_label_order_and_holds_the_visible_choices_fixed():
    rows = s.pilot()
    assert len(rows) == len({r["id"] for r in rows}) == 3456
    expect = {"".join(v) for v in itertools.permutations("ABCD")}
    for i in range(0, len(rows), 288):
        part = rows[i : i + 288]
        assert len({str(r["list"]) for r in part}) == 1
        assert len({r["question"] for r in part}) == 1
        assert len({str(r["options"]) for r in part}) == 2
        assert all(
            r["options"][r["slot"]] == r["list"][-1 if r["cue"] else 0] for r in part
        )
        for mask in s.PILOT["masks"]:
            for slot in (0, 1):
                group = [r for r in part if r["mask"] == mask and r["slot"] == slot]
                assert len(group) == 24 and {r["letters"] for r in group} == expect
    for i, r in enumerate(rows):
        q = rows[i ^ 1]
        assert r["prompt_gold"] != q["prompt_gold"]
        assert (
            r["letters"][:2] == q["letters"][:2][::-1]
            and r["letters"][2:] == q["letters"][2:]
        )
        assert r["letters"][r["slot"]] == "ABCD"[r["prompt_gold"]]


def test_pilot_preserves_failures_and_reports_each_six_pair_count():
    from experiments.cale import spacing_pilot as pilot

    data = pilot.report()
    assert len(data["by_form"]) == 6
    for key, row in data["by_form"].items():
        assert int(key) in s.PILOT["masks"]
        assert row["n"] == 576 and sum(row["by_pair"].values()) == row["right"]
        assert row["pass"] == (
            row["right"] >= 490 and min(row["by_pair"].values()) >= 72
        )
    assert data["pass"] == all(r["pass"] for r in data["by_form"].values())


def test_new_orders_and_same_letter_pairs_cross_both_cues_and_all_positions():
    from collections import Counter

    from experiments.cale import spacing_plan as p

    assert p.unique() == 9168
    for seed, name in p.SEEDS.items():
        assert p.verify(p.ROOT / name) == seed
        rows = p.generate(seed)
        assert len(rows) == 2304
        for index, r in enumerate(rows):
            peer = rows[index ^ 3]
            assert r["prompt_gold"] == peer["prompt_gold"] and r["slot"] != peer["slot"]
        for start in range(0, len(rows), 48):
            part = rows[start : start + 48]
            assert len({r["question"] for r in part}) == 1
            assert {r["mask"] for r in part} == set(p.FORMS)
            assert Counter(r["prompt_gold"] for r in part) == Counter(
                {i: 12 for i in range(4)}
            )


def test_wrong_peer_and_wrong_rescue_cannot_pass():
    import numpy as np
    import pytest

    from experiments.cale import spacing_data as d

    z = np.zeros((len(d.p.KEYS), 8, 4))
    z[0] = np.arange(32).reshape(8, 4)
    z[d.p.KEYS.index("full")] = z[0, np.arange(8) ^ 1]
    d.verify_scores(z, z[0])
    for name in ("full", "b.rescue", "s.revert.fixed", "s.rescue.fixed", "b.revert"):
        broken = z.copy()
        broken[d.p.KEYS.index(name), 1, 2] += 1
        with pytest.raises(ValueError):
            d.verify_scores(broken, z[0])


def test_grade_keeps_ties_and_rejects_a_single_unstable_crossed_cell():
    import numpy as np

    from experiments.cale import spacing_data as d

    y = np.zeros(d.SHAPE, dtype=int)
    z = np.eye(4)[y]
    assert d.grade(z, y)["pass"]
    z[:25, 2, 0, 1, 1, :] = 0
    result = d.grade(z, y)
    assert not result["pass"] and result["min_cell"] == 71
    assert result["forms"]["1"]["ties"] == 25
    assert result["forms"]["1"]["vs_default"]["lost"] == 25


def test_failed_aggregate_can_be_reproduced_from_the_three_letter_pairs():
    from experiments.cale import spacing_failures as failure

    expected = failure.p.preflight.read(failure.p.ROOT / "spacing-failures.json")
    assert expected == failure.report()
    for name, d_hits in (("212", 13), ("213", 12)):
        tally = expected["groups"][name]["BD"]["counts"][4]
        assert sum(tally) == 32 and tally[1] == 17 and tally[3] == d_hits
