import numpy as np
import pytest

from experiments.cale import write24_context as c


def setup_cube():
    y = np.zeros((2, 2, 3), dtype=int)
    ids = np.arange(y.size).reshape(y.shape)
    scores = np.stack([np.eye(4)[y ^ (i % 2)] for i in range(8)])
    return scores, y, y ^ 1, ids


def test_plan_and_pair_bit_order_are_frozen():
    plan = c.preflight.read(c.match_plan.ROOT / "write24-context-plan.json")
    assert c.lab_plan.digest(plan) == c.DESIGN
    assert plan["pairs"] == [[i, i + 1] for i in range(0, 8, 2)]
    result, stable = c.examine(*setup_cube())
    assert stable.all() and result["patterns"]["1111"] == 12
    assert result["all_four"]["lists_all"] == 2
    assert result["winner_changes"]["experts"]["m3-m7"] == 0
    assert result["winner_changes"]["residual"]["m6-m7"] == 12


def test_endpoint_success_can_hide_a_tie_or_third_choice():
    scores, *labels = setup_cube()
    scores[2, 0, 1, 2] = 0
    scores[5, 1, 1, 0] = [0, 0, 1, 0]
    result, stable = c.examine(scores, *labels)
    assert result["endpoints"]["inputs"] == result["switches"]["inputs"] == 12
    assert result["all_four"] == {"inputs": 10, "lists_any": 2, "lists_all": 0}
    assert result["interior_failure"]["inputs"] == 2
    assert result["patterns"]["1011"] == result["patterns"]["1101"] == 1
    example = result["examples"]["interior_failure"]
    assert example["id"] == "5" and example["winners"][2] == 4
    assert result["winner_changes"]["attention"]["m0-m2"] == 1
    assert not stable[0, 1, 2]


def test_missing_switches_do_not_count_as_interior_failures():
    scores, *labels = setup_cube()
    scores[7] = scores[0]
    result, _ = c.examine(scores, *labels)
    assert result["patterns"]["1110"] == 12
    assert not result["interior_failure"]["inputs"] and not result["examples"]
    scores[4, 1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="invalid factorial"):
        c.examine(scores, *labels)
