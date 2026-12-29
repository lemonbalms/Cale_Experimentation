"""Post hoc drop-one analysis must distinguish reversals from new errors."""

import numpy as np
import pytest

from experiments.cale import duet_extra as d


def test_all_thirteen_single_knockouts_and_bracket_states():
    assert len(d.OTHERS) == 13
    for i in d.OTHERS:
        code = d.PATHS[f"drop.{i}"]
        assert {j + 25 for j, bit in enumerate(code) if bit == "0"} == {27, 31, i}
    assert len(d.PATHS) == len(set(d.PATHS.values()))
    good = {k: [0, 1, 2, 3] for k in d.KEYS}
    d.replay(good, good)
    with pytest.raises(ValueError, match="reference route"):
        d.replay(good, good | {"cut.pair": [1, 2, 3, 4]})


def test_drop_one_splits_rescue_loss_and_gain():
    eye = np.eye(4)
    y = np.tile([0, 1], (4, 1))
    z = {k: eye[[1, 1, 1, 1]] for k in d.KEYS}
    z["l"] = eye[[0, 0, 0, 0]]
    z["cut.pair"] = eye[[1, 1, 1, 0]]
    z["drop.35"] = eye[[0, 1, 2, 1]]
    result = d.profile(z, y)
    assert result["n"] == 3
    assert result["changes"]["drop.35"] == {
        "lost": 2,
        "gained": 1,
        "still_new": 1,
        "back_to_old": 1,
        "neither": 1,
    }
