import numpy as np
import pytest

from experiments.cale import trio_data as data
from experiments.cale import trio_plan as p
from experiments.cale import trio_stats as stats


def test_inputs_bind_layout_and_adjustments():
    assert p.RULES["projection_paths"] == p.PROJECTIONS and isinstance(
        p.RULES["projection"], str
    )
    assert len(set(p.ARMS)) == len(p.ARMS) == 112
    assert p.lab_plan.digest(data.trio_replay.main(p.ROOT)) == p.PROBE
    for seed in p.SEEDS:
        c = data.inputs()[str(seed)]
        assert p.contract(seed, p.generate(seed), c["input"]) == c
    for mode, opposite in (("pass", "cut"), ("cut", "pass")):
        for k, sites in p.CUBE.items():
            a = p.PRIMARY[mode + "." + k]
            b = p.SECOND[opposite + "." + k]
            assert sum(int(x) for x in a) == (
                len(sites) if mode == "pass" else 15 - len(sites)
            )
            assert all(x != y for x, y in zip(a, b, strict=True))


def test_exact_tail_and_streamed_bounds():
    assert stats.exact_lower(np.tile([1] * 24, 4)) == 1
    assert stats.exact_lower(np.repeat([-2, 0, 0, 2], 24)) == 0
    assert stats.exact_lower(np.tile([0, 1], 48)) < 0.4
    with pytest.raises(ValueError, match="discrete units"):
        stats.exact_lower(np.full(96, 0.5))
    x = np.column_stack(
        (np.repeat([0.0, 1.0, 2.0, 3.0], 24), np.tile(np.arange(24), 4))
    )
    n = 20481
    y = stats.continuous_lower(x, 817, n)
    rng = np.random.default_rng(817)
    raw = rng.integers(0, 24, size=(n, 4, 24), dtype=np.int32)
    draws = raw + np.arange(4)[None, :, None] * 24
    expected = x[draws].mean(axis=(1, 2))
    assert y[0] == 1.5
    assert np.array_equal(y, np.sort(expected, axis=0)[(n - 1) // stats.DENOM])
