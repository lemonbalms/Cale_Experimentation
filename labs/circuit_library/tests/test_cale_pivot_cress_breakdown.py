import numpy as np

from experiments.cale.pivot_cress_breakdown import path, transitions


def test_strict_to_tie_is_a_loss_even_when_gold_stays_on_top():
    x = np.zeros((4, 10))
    x[:, 4] = [2, 2, 0, -1]
    x[:, 7] = [2, 2, 0, 0]
    x[:, 8] = [1, 1, 0, -1]
    y = x[[2, 3, 0, 1]]
    assert transitions(x, y).tolist() == [[0, 1, 1], [1, 0, 0], [1, 0, 0]]


def test_ratio_uses_paired_cell_and_does_not_clip_or_divide_by_zero():
    rows = []
    for gap in [1, 3]:
        rows.append(
            {
                "means": {
                    "full": [0, gap, 0, 0, 3],
                    "part": [0, 2, 0, 0, 3],
                    "need": [0, 1, 0, 0, 3],
                },
                "energy": {k: [100, 2, 0, 2, 0] for k in ("part", "need")},
            }
        )
    r = path(rows)["part"]
    assert r["max_cell_ratio"] == [1, 2] and r["ratio_of_means"] == [1, 1]
    rows[0]["means"]["full"][1] = 0
    assert "ratio_of_means" not in path(rows)["part"]
