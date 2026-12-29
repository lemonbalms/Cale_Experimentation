import numpy as np
import pytest

from experiments.cale import pivot_receiver_audit as audit


def test_all_receiver_cells_recover_individual_direction_and_control_counts():
    report = audit.main()
    assert report == audit.current.p.preflight.read(
        audit.ROOT / "pivot-receiver-audit.json"
    )
    for g, group in report["cohorts"].items():
        previous = g in ("265", "266")
        src = "edge" if previous else "factor"
        obj = audit.current.p.preflight.read(audit.ROOT / f"pivot-{src}.json")[
            "cohorts"
        ][g]
        scores = obj["results" if previous else "scores"]
        for t, side in enumerate(group["directions"]):
            for j, k in enumerate(group["arms"]):
                assert sum(int(x[j]) for x in side["rows"]) == scores[k]["other"][t]
            if previous:
                assert (
                    side["counts"]["0101"]
                    == obj["transitions"]["tail"]["both_contrasts_on_same_item"][t]
                )
            else:
                for v in group["matched"].values():
                    assert sum(item[t] for item in v.values()) == 96
    assert report["cohorts"]["270"]["matched"]["cut_delimiters_vs_cut_tail"] == {
        "first_only": [20, 83],
        "second_only": [8, 0],
        "same": [68, 13],
    }


def test_patterns_keep_nonmonotone_examples_and_reject_nonbinary_counts():
    values = np.zeros((4, 96, 2), int)
    values[:, 0, 1] = [1, 0, 1, 0]
    assert audit.patterns(values)[1]["rows"][0] == "1010"
    values[0, 3, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        audit.patterns(values)
