"""A return must restore the original answer in both propagation settings."""

import pytest

from experiments.cale import pivot_splice_cases as c


@pytest.mark.parametrize(
    "kind,key,score",
    [
        ("wrong_original", "clean", 0),
        ("control_changed", "last.two.move", 0),
        ("one_mode", "free.two.swap", 1),
        ("switched", "last.both.swap", 0),
        ("back", "last.both.swap", 1),
    ],
)
def test_labels_distinguish_ties_and_control_failures(kind, key, score):
    trial = {a: 1 for a in c.f.ARMS}
    for mode in c.f.MODE:
        trial[mode + ".two.swap"] = -1
    trial[key] = score
    assert c.classify(trial, [["", v, -v] for v in trial.values()]) == kind


@pytest.mark.parametrize("key", c.f.GROUPS)
def test_matched_lists_join_within_one_cohort(key):
    results = c.main(key)
    for block in results.values():
        ids = []
        for k in ("A0", "A1", "B0", "B1"):
            r = block[k]
            assert sum(v for v in r.values() if type(v) is int) == 96
            assert set(r["returns"]) <= set(r["transfers"]) <= set(range(1, 97))
            ids.append(r["transfers"])
        assert block["all_four"] == [
            j for j in range(1, 97) if all(j in v for v in ids)
        ]
        assert block["both_prompts"] == [
            sorted(set(ids[t]).intersection(ids[t + 2])) for t in range(2)
        ]
    if key == "fork":
        assert 16 in results["314"]["A0"]["returns"]
        assert all(not b["all_four"] for b in results.values())
    else:
        for g, discord, alpha in (("316", 75, 69), ("317", 69, 68)):
            d = results[g]["A0"]["original_diagnostic"]
            assert (d["disagree"], d["position_only"], d["alphabetic_only"]) == (
                discord,
                0,
                alpha,
            )


def test_diagnostic_does_not_award_ties_or_count_agreement_as_distinct():
    rows = [[["동점"]], [["A"]], [["A"]], [["A"]]]
    assert c.alternative_rules(["ATBC", "ATBC", "TABD", "ZXWV"], rows, 0) == {
        "alphabetic": 2,
        "disagree": 2,
        "position_only": 0,
        "alphabetic_only": 1,
        "absent_A": 1,
    }
