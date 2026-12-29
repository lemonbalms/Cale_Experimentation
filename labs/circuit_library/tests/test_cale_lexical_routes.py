import numpy as np

from experiments.cale import lexical_routes as route


def test_disjoint_outcomes_require_the_same_example_and_count_ties_as_failures():
    eye = np.eye(4)
    z = {
        "base": eye[[0, 0, 0, 0, 1, 0]],
        "token": eye[[1, 1, 1, 1, 1, 2]],
        "block": eye[[0, 0, 1, 2, 0, 0]],
        "keep": eye[[1, 1, 1, 2, 1, 1]],
    }
    z["keep"][1, 0] = 1
    assert route.classify(z, np.zeros(6, dtype=int)).tolist() == [
        "both",
        "block_only",
        "keep_only",
        "neither",
        "outside",
        "outside",
    ]
