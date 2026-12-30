import json

import numpy as np
import pytest

from experiments.cale import pivot_context_gap_report as r


def test_any_shared_nonlinear_reader_and_two_offsets_cancel():
    def f(x):
        return x**3 - x**2 + 2

    x, y, z, w = map(f, [1, 8, 2, 4])
    offsets = np.array([[19, -5]])
    interaction = r.residual(*[offsets + v for v in (x, y, z, w)])
    assert interaction[0, 0] != 0 and not r.paired(interaction).any()
    interaction[0, 1] -= 2
    assert r.paired(interaction).item() == 1


def test_projected_corner_change_must_agree_across_both_contexts():
    sample = np.array([[3.0, 1.0, 1.0], [-3.0, -2.0, -2.0]])
    assert r.closure(sample) == 0
    sample[1, 0] += 0.0001
    with pytest.raises(ValueError, match="closure"):
        r.closure(sample)


def test_replay_crossed_reader():
    saved = json.loads((r.pivot_deposit.ROOT / "pivot-context-gap.json").read_text())
    assert r.main() == saved
    for name in ("discovery", "held_out"):
        assert len(saved[name]) == 12
        for item in saved[name].values():
            assert item["last"]["left"] + item["last"]["right"] == pytest.approx(
                2 * item["last"]["mean"]
            )
