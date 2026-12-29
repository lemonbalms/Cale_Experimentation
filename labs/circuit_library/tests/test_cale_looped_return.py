import json
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import looped_return as r
from experiments.cale import looped_return_full as z

ROOT = Path("experiments/cale")


def test_opposite_direction_mapping_is_a_prediction_for_every_pairing():
    orders = list(permutations(range(4)))
    assert sum(r.reply(s) == r.ORIGINAL for s in orders) == 8
    for order in orders:
        back = r.reply(order)
        assert back in r.PAIRINGS
        assert all(order[h] + order[back[h]] == 3 for h in range(4))
    assert r.reply(z.ORDER) == (2, 3, 0, 1)
    with pytest.raises(ValueError):
        r.reply((0, 0, 1, 3))


def test_broken_pointer_can_mark_a_wall_and_repair_changes_tie_order():
    q = r.inputs(5)[34]
    assert q[22] == "#"
    dist = r.distances(q, 5)
    x = {k: r.simulate(q, 5, dist, *v) for k, v in z.ARMS.items()}
    assert x["address"][22] == "o" and x["wrong_return"] == q
    assert x["repair"] != x["restore"]
    assert {k: r.f.shortest(q, v, 5) for k, v in x.items()} == {
        "address": False,
        "wrong_return": False,
        "repair": True,
        "restore": True,
    }
    with pytest.raises(ValueError, match="no route"):
        r.distances("S##G", 2)


def test_all_address_and_value_combinations_forecast_the_entire_marked_grid():
    small = json.loads((ROOT / "looped-return.json").read_text())
    assert small["weights"] == r.d.m.SHA256
    for data, n in zip(small["tests"], [6792, 192], strict=True):
        assert data["items"] == data["restored"] == n
        assert data["classification_errors"] == data["prediction_errors"] == 0
        assert data["predicted_all"] == data["all_correct"] == 24
        assert len(data["matrix"]) == 24
        for row in data["matrix"]:
            expected = r.reply(tuple(row["order"]))
            assert tuple(row["return"]) == expected
            assert [tuple(v["read"]) for v in row["trials"]] == list(r.PAIRINGS)
            for v in row["trials"]:
                assert not v["errors"]
                if tuple(v["read"]) == expected:
                    assert v["solved"] == n
                elif n == 6792:
                    assert v["solved"] == 1184
                else:
                    assert 0 <= v["solved"] <= 4


def test_full_mazes_match_all_forecasts_and_control_norms():
    plan = json.loads((ROOT / "looped-return-predictions.json").read_text())
    results = json.loads((ROOT / "looped-return-full.json").read_text())["results"]
    saved = json.loads((ROOT / "looped-full.json").read_text())
    assert saved["outputs_sha256"] == results["restore"]["observed"]
    for k, trial in results.items():
        assert not trial["errors"] and trial["first_fixed"][0] > 0
        assert trial["observed"] == plan["arms"][k]["predicted"]
        assert (
            trial["correct"]
            == plan["arms"][k]["correct"]
            == (1000 if k in ("repair", "restore") else 0)
        )
    assert results["wrong_return"]["matrices"] == results["repair"]["matrices"]
    assert results["repair"]["matrices"]["L0.Wv"] == {"entries": 8, "squared_norm": 8}
    assert results["repair"]["unlike_reference"] == 960


@pytest.mark.skipif("LOOPED_MAZE_DIR" not in os.environ, reason="needs published mazes")
def test_start_side_bfs_independently_predicts_repaired_checkpoint(monkeypatch):
    questions, answer = r.f.records(Path(os.environ["LOOPED_MAZE_DIR"]))
    monkeypatch.setattr(r.e, "ORDER", tuple(r.e.ORDER[i] for i in z.ORDER))
    alternate = []
    for q in questions:
        seq = [r.d.CHARS.index(c) for c in q]
        out = r.e.reference(seq, "base", 30)
        alternate.append("".join(r.d.CHARS[j] for j in out))
    data = json.loads((ROOT / "looped-return-full.json").read_text())
    assert z.digest(alternate) == data["results"]["repair"]["observed"]
    assert sum(a != b for a, b in zip(alternate, answer, strict=True)) == 960


@pytest.mark.skipif(
    "LOOPED_MAZE_DIR" not in os.environ, reason="needs published weights"
)
def test_edited_checkpoint_on_independent_examples_and_no_disk_changes():
    from experiments.cale import looped_return_figure as figure

    path = Path(os.environ["LOOPED_MAZE_DIR"]) / "maze.npz"
    w = r.d.m.read(path)
    grids = r.inputs(5)[::16]
    for k, (order, rev) in z.ARMS.items():
        net = r.edit(w, order, rev)
        expected = [r.simulate(g, 5, r.distances(g, 5), order, rev) for g in grids]
        assert r.forward(net, grids, 5) == expected, k
    for k, v in r.d.m.read(path).items():
        np.testing.assert_array_equal(v, w[k])
    assert figure.build(path) == (ROOT / "return.html").read_text().strip()
