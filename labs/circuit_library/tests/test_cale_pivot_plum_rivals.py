"""Check a peer moving up with no change in correctness."""

import numpy as np
import pytest

from experiments.cale.pivot_plum_rivals import count


def test_alternative_can_take_second_place_without_becoming_the_prediction():
    raw = np.array([[8, 5, 7, 1, 0, 32, 34, 8, 7, 5], [8, 6, 5, 4, 0, 32, 33, 8, 6, 6]])
    assert count(raw, 32, 34) == {
        "n": 2,
        "peer": 1,
        "strictPeerWin": 0,
        "peerAboveFrozen": 1,
        "stronger": 1,
        "penalty": 1.0,
    }
    raw[0, 9] = 9
    with pytest.raises(ValueError, match="rival"):
        count(raw, 32, 34)
