import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import looped_edits as e
from experiments.cale import looped_wave as wave

ROOT = Path("experiments/cale")


def test_fixed_tie_order_and_wall_penalty():
    assert wave.bfs("S       G", "base", 3) == "S  o  ooG"
    assert wave.bfs("S       G", "reverse_priority", 3) == "Soo  o  G"
    maze = [2, 0, 3, 0, 0, 0, 0, 0, 0]
    assert e.reference(maze, "base") is None
    assert e.reference(maze, "stronger_walls") is None
    assert e.reference(maze, "through_walls") == [2, 4, 3, 0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        e.reference(maze, "unregistered")
    with pytest.raises(ValueError):
        e.reference(maze, "base", 4)


def test_three_edits_and_opposite_control_with_restore():
    saved = json.loads((ROOT / "looped-edits.json").read_text())
    report = saved["edits"]
    assert saved["tied"] + saved["unique"] == saved["reachable"] == 6792
    assert report["reverse_priority"]["unique_changed"] == 0
    assert report["reverse_priority"]["tied_changed"] == saved["tied"]
    positive = report["through_walls"]
    negative = report["stronger_walls"]
    assert positive["norm"] == negative["norm"]
    assert positive["crossed_wall_originally_unreachable"] == 9216 - 6792
    assert negative["unique_changed"] == negative["tied_changed"] == 0
    for k, r in report.items():
        assert len(r["entries"]) == e.SIZES[k] and r["restored"] == 9216
    if "LOOPED_MAZE_DIR" not in os.environ:
        pytest.skip("set LOOPED_MAZE_DIR to replay the pinned weights")
    path = Path(os.environ["LOOPED_MAZE_DIR"]) / "maze.npz"
    net = e.m.read(path)
    for rule in e.SIZES:
        key, new = e.edit(net, rule)
        assert not np.shares_memory(net[key], new)
    assert e.verify(path) == saved


def test_first_changed_and_unchanged_big_maze_and_independent_all_predictions():
    stored = json.loads((ROOT / "looped-wave.json").read_text())
    assert stored["exact_new_rule"] == 1000
    assert stored["actual_changes"] == stored["predicted_changes"]
    assert stored["restore_changed"] == len(stored["actual_changes"]) > 0
    if "LOOPED_MAZE_DIR" not in os.environ:
        pytest.skip("set LOOPED_MAZE_DIR for public files")
    root = Path(os.environ["LOOPED_MAZE_DIR"])
    qs, orig = wave.test.records(root)
    expected = [wave.bfs(q, "from_start") for q in qs]
    assert wave.digest(orig) == stored["output_original"]
    assert wave.digest(expected) == stored["output_edited"]
    changed = [i for i in range(1000) if orig[i] != expected[i]]
    assert changed == stored["actual_changes"]
    net = e.m.read(root / "maze.npz")
    key, new = e.edit(net, "from_start")
    ids = [changed[0], next(i for i in range(1000) if i not in changed)]
    for w, ans in ((net | {key: new}, expected), (net, orig)):
        z, _ = wave.test.d.solve(w, [qs[i] for i in ids], 30)
        assert z == [ans[i] for i in ids]
