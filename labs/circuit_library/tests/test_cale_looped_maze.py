"""Generate all small mazes, verify the oracle, and cross-check both runners."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments.cale import looped_demo as demo
from experiments.cale import looped_maze as m

ROOT = Path("experiments/cale")


def test_oracle_retains_all_equal_shortest_paths_and_forbids_extra_marks():
    x = [2, 1, 1, 1, 1, 1, 1, 1, 3]
    paths = m.paths(x)
    assert len(paths) == 6
    assert m.matches([2, 4, 4, 1, 1, 4, 1, 1, 3], x, paths)
    assert not m.matches([2, 4, 4, 4, 1, 4, 1, 1, 3], x, paths)
    assert not m.matches([2, 4, 4, 1, 0, 4, 1, 1, 3], x, paths)
    assert not m.paths([2, 0, 1, 0, 0, 0, 1, 0, 3])
    assert demo.distance("S       G", 3) == 4


def test_reachable_inputs_and_adjacent_endpoints_are_counted_separately():
    x = list(m.cases())
    assert len(x) == len(set(map(tuple, x))) == 9216
    paths = [m.paths(t) for t in x]
    assert sum(bool(p) for p in paths) == 6792
    assert sum(0 in p for p in paths) == 3072
    assert sum(len(p) == 1 for p in paths) == 5792


def test_runners_fail_on_changed_inputs(tmp_path):
    file = tmp_path / "bad"
    file.write_text("unexpected data")
    for load in (m.read, demo.examples):
        with pytest.raises(ValueError, match="unexpected"):
            load(file)


def test_public_weights_full_matrices_and_saved_outputs():
    if "LOOPED_MAZE_DIR" not in os.environ:
        pytest.skip("requires the two pinned public files")
    path = Path(os.environ["LOOPED_MAZE_DIR"])
    w = path / "maze.npz"
    model = m.read(w)
    x = np.array(list(m.cases())[::47])
    expected = m.run(model, x, m.STEPS)[1][m.STEPS]
    questions = ["".join(demo.CHARS[i] for i in row) for row in x]
    result, _ = demo.solve(model, questions, 3)
    assert result == ["".join(demo.CHARS[i] for i in row) for row in expected]
    assert m.check(w) == json.loads((ROOT / "looped-maze.json").read_text())
    rec = demo.check(w, path / "maze_tests.js")
    assert rec == json.loads((ROOT / "looped-demo.json").read_text())
    assert rec["rows"] == rec["exact"] == rec["fixed"] == 50
