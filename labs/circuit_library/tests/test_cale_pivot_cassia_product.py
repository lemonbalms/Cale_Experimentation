import numpy as np

from experiments.cale.pivot_cassia_product import components


def test_both_changes_can_cancel_despite_large_single_factor_effects():
    data = components(*[np.asarray([v], float) for v in [4, -1, 1, -4]])
    assert data["up_only"][0] == -12
    assert data["gate_only"][0] == 3
    assert data["interaction"][0] == 9
    assert data["joint"][0] == data["rounded_joint"][0] == 0


def test_small_product_change_can_disappear_in_bfloat16():
    x = components(*[np.asarray([v], float) for v in [1, 1, 1 + 1 / 128, 1 - 1 / 128]])
    assert x["joint"][0] < 0 and x["rounded_joint"][0] == 0
