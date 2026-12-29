"""Holdout contracts and rejection of accidentally comparing to the same context."""

from copy import deepcopy

import pytest

from experiments.cale import loads_report as r


def test_frozen_layout_retains_target_and_varies_only_peers():
    p = r.p
    for seed in p.SEEDS:
        rows = p.generate(seed)
        frozen = p.inputs()[str(seed)]
        assert p.contract(seed, rows, frozen["inputs"]) == frozen
        for x in p.forms(seed):
            for k in range(48):
                left, right = p.layouts(seed, k, x)
                assert left[0] == right[0] and not set(left[1:]) & set(right[1:])
                target = rows[left[0]]
                if x == "orig":
                    assert target["slot"] == 0 and target["mask"] == -1
                else:
                    assert target["letters"][:2] == "BD" and target["mask"] == int(x)
                for i, j in zip(left[1:], right[1:], strict=True):
                    assert (rows[i]["question"] == rows[j]["question"]) == (x != "orig")


def fixture():
    m = r.ALL
    a = [0, 1, 0, 3]
    b = [0, 2, 0, 3]
    z = [
        {"native": x, "zero": y, "all": y, "back": x, "alone": a}
        for x, y in ((a, b), (b, a))
    ]
    flags = [
        {
            "native": [0, m, m],
            "zero": [m, 0, m],
            "all": [m, 0, m],
            "back": [0, m, m],
            "alone": ([0, m, 0] if i == 0 else [m, 0, 0]),
        }
        for i in range(2)
    ]
    return {"scores": z, "loads": [6] * 40, "different": flags}


def test_hidden_miss_fails_even_with_complete_answer_agreement():
    item = fixture()
    r.validate(item, 94)
    rows = [({"orig": deepcopy(item)}, 3) for _ in range(96)]

    def verdict():
        return r.assess(rows, "orig")[0]["verdict"]

    assert verdict()["primary"]
    rows[0][0]["orig"]["different"][1]["all"][1] = 4
    assert not verdict()["primary"] and not verdict()["count_exchange"]
    with pytest.raises(ValueError, match="two panels"):
        r.assess(rows[:48], "orig")


def test_final_score_mismatch_is_detected_despite_same_winner():
    record = fixture()
    record["scores"][0]["all"] = [0, 2.125, 0, 3]
    with pytest.raises(ValueError, match="final readout"):
        r.validate(record, 95)
