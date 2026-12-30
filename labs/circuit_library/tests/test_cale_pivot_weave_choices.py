import json

from experiments.cale import pivot_weave_choices as r


def test_reciprocal_arm_uses_opposite_row_and_original_head():
    assert r.locate("0") == ("native.clean", 0)
    assert r.locate("2") == ("2.x", 0)
    assert r.locate("8") == ("7.y", 1)
    assert r.locate("15") == ("native.swap", 1)
    assert r.locate("residual_plus") == ("residual_plus.x", 0)


def test_unrelated_answer_and_tie_are_never_counted_as_donor():
    score = {
        "top": [[33, 35], [35, 33], [32, 35], [35, 33]],
        "values": [[2, 0], [1, 0], [2, 0], [1, 1]],
    }
    assert [r.classify(score, i, "B", "D") for i in range(4)] == [
        "correct",
        "donor",
        "other",
        "tie",
    ]


def test_replay_top_choices_and_reciprocity():
    d = r.main()
    assert d == json.loads((r.p.ROOT / "pivot-weave-choices.json").read_text())
    for key, frame in d["frames"].items():
        if key.endswith(".last"):
            # All contexts exchanged with x is the reverse recipient under y.
            assert frame["15"]["donor"] == frame["swap"]["correct"]
            assert frame["15"]["correct"] == frame["swap"]["donor"]
            assert frame["15"]["tie"] == frame["swap"]["tie"]
        for row in frame.values():
            assert 2 * row["both_to_donor"] <= row["correct_to_donor"] <= row["donor"]
