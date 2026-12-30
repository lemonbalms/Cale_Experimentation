"""Check per-layer equality masks and raw 64-row counterfactual measurements."""

import json
from copy import deepcopy

import pytest

from experiments.cale import pivot_tally_report as r

ROOT = r.p.ROOT


def read(f):
    return json.loads((ROOT / f).read_text())


def test_paired_histograms_recompute_the_report_from_every_record():
    report = r.main()
    assert report == read("pivot-tally.json")
    records = {a["word"]: a for a in report["cases"]}
    assert len(records) == 62
    for job in range(3):
        for row in read(f"pivot-374/tally-{job}.json")["items"]:
            case = records[row["meta"]["word"]]
            for side in r.p.SIDES:
                other = "company" if side == "screen" else "screen"
                for mode in r.p.MODES[1:]:
                    key = side + "." + mode
                    expected = side if mode == "restore" else other
                    ref = expected + (".grid" if mode == "grid" else ".native")
                    mask = row["different"][key][
                        2 if mode == "grid" else int(expected == "company")
                    ]
                    result = case["match"][key]
                    assert result["equal_layers"] == 40 - sum(
                        (mask >> i) & 1 for i in range(40)
                    )
                    assert result["score_equal"] == (
                        row["scores"][key] == row["scores"][ref]
                    )
                    score = row["scores"][key]
                    v = score["values"]
                    assert (
                        case["outcome"][key]["lead"]
                        == score["letters"][0] - v[int(score["top"][0] == 32)]
                    )


def test_reject_altered_loads_states_or_provenance():
    original = read("pivot-374/tally-0.json")["items"][0]
    prev = read("pivot-372/company-0.json")["items"][0]
    for error in ("assignment", "peer counts", "state mask", "native replay"):
        bad = deepcopy(original)
        if error == "assignment":
            bad["meta"]["slot"] += 1
        elif error == "peer counts":
            bad["counts"][13][1][3] += 1
        elif error == "state mask":
            bad["different"]["screen.first"][1] = 2**40
        else:
            bad["scores"]["screen.native"]["letters"][0] += 1
        with pytest.raises(ValueError, match=error):
            r.validate(bad, original["meta"], prev)
