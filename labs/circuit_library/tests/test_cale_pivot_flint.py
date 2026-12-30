"""Independent list exclusion checks and controlled mutation of a toy six-row head."""

import json

import pytest

from experiments.cale import pivot_flint as p


def test_nonoverlapping_replay_with_partner_order_preserved():
    assert json.loads((p.ROOT / "pivot-flint-inputs.json").read_bytes()) == p.spec()
    seen, full, middle = p.old.history()
    for pair in p.old.pairs():
        for x in pair:
            seen.update([frozenset(x[:5]), frozenset(x[1:])])
            full.add(frozenset(x))
            middle.add(frozenset(x[1:5]))
    assert len(p.pairs()) == 288
    for i, (x, y) in enumerate(p.pairs()):
        panel = p.PANELS[i // 96]
        assert x[:5] == y[:5] and {x[-1], y[-1]} == set(panel)
        if i >= 96:
            assert x[0] == "BD"[i % 2]
        for w in (x, y):
            assert len(set(w)) == len(w) == 6 and frozenset(w) not in full
            full.add(frozenset(w))
        assert frozenset(x[:5]) not in seen and frozenset(x[1:5]) not in middle
        seen.add(frozenset(x[:5]))
        middle.add(frozenset(x[1:5]))


def test_constrained_rows_and_both_signed_controls():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_flint_gpu as g

    rows = torch.zeros(6, 2048, dtype=torch.bfloat16)
    weights = torch.eye(6, 2048, dtype=torch.float64)
    fit = {
        "directions": {
            key: {"axes": weights[:3].tolist(), "controls": weights[3:].tolist()}
            for key in p.fit.METHODS
        }
    }
    edits, stats = g.variants(rows, fit, torch.zeros(48, 2048, dtype=torch.float64))
    assert tuple(edits) == p.EDITED and tuple(stats) == p.MODES
    for w in edits.values():
        assert w[::2].equal(-w[1::2]) and w.count_nonzero() == 6
        assert not (w != 0).any(dim=0)[6:].any()


def test_projection_reversal_uses_the_same_peer():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_flint_gpu as g

    x = torch.arange(256).reshape(64, 4).bfloat16()
    y = g.residual(x.repeat(1, 2048), torch.eye(1, 8192, dtype=torch.float64)[0])[0]
    assert g.g.s.peer(y["rest"]).equal(y["core"])
    assert tuple(y) == p.ARMS
