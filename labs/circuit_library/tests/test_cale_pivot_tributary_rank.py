import json

import numpy as np
import pytest

from experiments.cale import pivot_tributary_rank as rank


def test_worst_panel_wins_without_access_to_scores_or_heldout_pairs():
    x = np.zeros((3, 2, 2, 17))
    x[:, :, :, 2] = 0.3
    x[:, :, :, 1] = 0.65
    x[:, 0, 1, 1] = 0.2
    x[:, :, :, 3] = 0.2
    x[:, :, :, 4:16] = (1 - x[:, :, :, :4].sum(-1, keepdims=True)) / 12
    x[:, :, :, -1] = 1
    order = rank.choose(x)
    assert order["order"][:3] == [2, 1, 3]
    assert order["groups"]["1"] == [[2], [1]]
    assert not set(order["groups"]["4"][0]) & set(order["groups"]["4"][1])
    with pytest.raises(ValueError, match="conservation"):
        rank.choose(x[:2])
    x[0, 1, 0, 6] += 1
    with pytest.raises(ValueError, match="conservation"):
        rank.choose(x)


@pytest.mark.skipif(
    not (rank.p.ROOT / "pivot-638/selection.json").exists(), reason="local discovery"
)
def test_rank_seal_matches_reserved_panel():
    chosen = json.loads((rank.p.ROOT / "pivot-638/selection.json").read_bytes())
    assert chosen == rank.selection(rank.p.ROOT)
