"""The same number can have four distinct counterfactual answers within one batch."""

import json

import numpy as np
import pytest

from experiments.cale import recombine_data as d
from experiments.cale import recombine_plan as p


def test_all_crossed_labels_are_sealed_and_not_in_earlier_cohorts():
    assert p.unique() == 8784
    for seed, name in p.SEEDS.items():
        assert p.verify(p.ROOT / name) == seed
        rows = p.generate(seed)
        pred = p.predictions(rows)
        for i, row in enumerate(rows):
            answers = [pred[k][i] for k in ("original", "swapped", "reversed", "cross")]
            assert sorted(answers) == [0, 1, 2, 3]
            assert row["question"].endswith("[" + ", ".join(row["list"]) + "]")
            assert row["options"][row["slot"]] == row["list"][-1 if row["cue"] else 0]
            for mode, values in pred["winner"].items():
                donor, site = mode.split("-")
                queried = p.SIDES[row["pair"]] == site
                assert values[i] == answers[int(queried and donor != "cue")]
                if queried and donor == "cross":
                    assert values[i] not in (answers[0], answers[3])
                    assert "ABCD"[values[i]] == rows[i ^ 7]["letters"][row["slot"]]


def test_detects_interleaved_prompts_and_changed_prediction(tmp_path):
    seed = 280340
    rows = p.generate(seed)
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match="row order"):
        p.validate(rows)
    folder = tmp_path / p.SEEDS[seed]
    folder.mkdir()
    (folder / "rules.json").write_text(json.dumps(p.contract(seed)))
    pred = p.predictions(p.generate(seed))
    pred["winner"]["cross-left"][0] = pred["cross"][0]
    (folder / "predictions.json").write_text(json.dumps(pred))
    with pytest.raises(ValueError, match="changed contract"):
        p.verify(folder)


def test_target_must_beat_strongest_alternative_with_no_ties():
    y = np.array([1, 1, 1])
    a = d.strength(np.array([[2, 3, 4, 2], [2, 3, 3, 1], [3, 6, 3, 4]]), y)
    assert a["margin"].tolist() == [-1, 0, 2]
    assert a["win"].tolist() == [2, 4, 1]
    assert a["choice"].tolist() == [-1, -1, 1]
    with pytest.raises(ValueError, match="invalid scores"):
        d.strength(np.full((3, 4), np.nan), y)


def test_disjoint_errors_in_any_xor_pair_fail_even_with_strong_cells():
    y = np.zeros(d.SHAPE, dtype=int)
    z = np.eye(4)[y]
    assert d.grade(z, y)["pass"]
    for panel in range(4):
        i = 24 * panel
        z[i : i + 5, 2, 0] = [0, 1, 0, 0]
        z[i + 5 : i + 10, 2, 7] = [0, 1, 0, 0]
    stats = d.grade(z, y)
    assert stats["min_cell"] == 76 and stats["min_pair"] == 56
    assert stats["paired"]["7"][2][0] == 56
    assert not stats["pass"]


def test_bad_panel_and_tied_answers_cannot_hide_behind_global_accuracy():
    y = np.zeros(d.SHAPE, dtype=int)
    z = np.eye(4)[y]
    z[24:36, 3, 5] = [1, 1, 0, 0]
    stats = d.grade(z, y)
    assert stats["min_cell"] == stats["min_pair"] == 84 and stats["ties"] == 12
    assert stats["tests"]["choice"]["panels"][1][29] == 0
    assert not stats["pass"]
