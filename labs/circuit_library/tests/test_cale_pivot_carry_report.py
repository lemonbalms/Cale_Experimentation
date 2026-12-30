import numpy as np
import pytest

from experiments.cale import pivot_carry_report as r


def test_factorial_contrasts_respect_path_and_background():
    z = r.effects({"full": 11, "carry": 6, "moe": 10, "attention": 4})
    assert z["majority"] == 1 and z["moe.alone.up"] == 4 and z["moe.after.up"] == 7
    assert z["attention.alone.down"] == 2 and z["attention.after.up"] == 1
    assert z["interaction.up"] == 3 and z["adaptive.up"] == 5


def test_adjustment_is_the_difference_of_effects_and_gates_depend_on_full():
    x = {
        a: {k: np.zeros((96, 17, 4, 4)) for k in ("scores", "wins")}
        for a in ("target", "control")
    }
    for key, values in (("target", (5, 4, 6, 7)), ("control", (4, 3, 2, 1))):
        for i, v in enumerate(values):
            for j in range(1, 4):
                x[key]["scores"][:, 3 * i + j, :, j] = v
    t, slots = r.terms(x)
    assert slots["margin"]["target"]["full"] == [5] * 4
    assert np.all(t["moe.alone.up.adjusted.margin"][0] == 3)
    assert not t["full.wins"][0].any()
    tests = {k: {"pass": True} for k in t}
    assert r.verdict(True, tests)["majority.margin"]
    tests["full.adjusted.margin"]["pass"] = False
    assert not r.verdict(True, tests)["majority.margin"]
    assert r.verdict(True, tests)["majority.wins"]
    assert not any(r.verdict(False, tests).values())


def test_missing_layer_or_reversed_norm_interval_rejected():
    z = [[0.1, 0.2], [0.3, 0.4]]
    row = {
        "reads": [[i, np.broadcast_to([0, 1, 0], (16, 2, 2, 3))] for i in r.p.LAYERS],
        "clamp": [[i, None if i == 34 else z, z] for i in range(34, 40)],
        "seed": np.ones((3, 4)),
    }
    assert r.geometry([row] * 96)["missing"] == 0
    row["clamp"][0][1] = z
    with pytest.raises(ValueError, match="location"):
        r.geometry([row] * 96)
    row["clamp"][0][1] = None
    z[0][0] = 0.5
    with pytest.raises(ValueError, match="norm"):
        r.geometry([row] * 96)
