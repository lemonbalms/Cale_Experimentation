import numpy as np
import pytest

from experiments.cale import pivot_readpair_boundary as b


def test_additive_gaps_are_centered_on_48():
    gaps = {"m48": -4, "h2": -2, "h3": -1, "other": -3}
    assert b.predict(gaps, ("h2", "h3")) == 1
    assert b.predict(gaps, ("h2", "h3", "other")) == 2
    with pytest.raises(ValueError):
        b.predict(gaps, ("h2", "h2"))
    assert b.events(
        np.array([1, 0, 1, 1]),
        np.array([0, 1, 1, 0]),
        np.array([True, True, True, False]),
    ) == (2, 1, 1, 1)


def test_joint_threshold_is_compatible_with_additivity():
    v = {k: np.zeros((2, 14)) for k in b.p.ARMS}
    for name, z in v.items():
        z[:, 8] = 1
        z[:, 3] = 33
        z[:, 5] = 4
        z[:, 0] = 4
        z[:, 9] = 3 if name in ("only.p2.1", "rest.p2.1") else 0
    v["m63"][0, [3, 5, 6, 9]] = [32, 6, 4, 6]
    v["m63"][0, 7] = 1
    a = b.boundary(v)
    assert a["patterns"] == {"0001": 1}
    assert a["result"]["p2"]["raw"] == (1, 1, 1, 0)


def test_exploratory_table_matches_measurements():
    path = b.p.ROOT / "PIVOT_READPAIR_BOUNDARY.md"
    if not (b.p.ROOT / "pivot-readpair.json").exists():
        pytest.skip("requires private results")
    assert path.read_text() == b.render(b.p.ROOT)
