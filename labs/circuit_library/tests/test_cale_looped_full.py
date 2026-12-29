import hashlib
import json
import os
from pathlib import Path

import pytest

from experiments.cale import looped_full as f


def test_valid_tie_wrong_route_and_unnecessary_marks():
    q = "S       G"
    for y in ("Soo  o  G", "S  o  ooG"):
        assert f.shortest(q, y, 3)
    for y in ("S o oo  G", "Soo oo  G", "Soo  o  #", "S o  o  G", "Soo"):
        assert not f.shortest(q, y, 3)
    assert not f.shortest("S #     G", "Soo  o  G", 3)
    assert f.shortest("SG       ", "SG       ", 3)


def test_pinned_split_and_fixed_point():
    if "LOOPED_MAZE_DIR" not in os.environ:
        pytest.skip("set LOOPED_MAZE_DIR to replay published data")
    root = Path(os.environ["LOOPED_MAZE_DIR"])
    q, labels = f.records(root)
    assert len(q) == 1000 and len(set(q)) == 1000
    rec = json.loads(Path("experiments/cale/looped-full.json").read_text())
    assert rec["dataset_sha256"] == f.SOURCE
    assert rec["weights_sha256"] == f.d.m.SHA256
    assert rec["unchanged"] == rec["exact"] == rec["shortest"] == 1000
    assert hashlib.sha256("".join(labels).encode()).hexdigest() == rec["outputs_sha256"]
    assert rec["first_fixed_loop"] == [2 * f.d.distance(x, 30) + 2 for x in q]
    assert len(rec["first_fixed_loop"]) == 1000
    assert all(f.shortest(a, b, 30) for a, b in zip(q, labels, strict=True))
    w = f.d.m.read(root / "maze.npz")
    pred, t = f.d.solve(w, q[-2:], 30)
    assert pred == labels[-2:] and t == rec["first_fixed_loop"][-2:]
