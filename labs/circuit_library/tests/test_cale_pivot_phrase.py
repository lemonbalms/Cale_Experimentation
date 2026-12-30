import json

import pytest

from experiments.cale import pivot_phrase as p


def test_cross_only_the_two_instructions_and_hold_the_lists_fixed():
    seen, full = p.inventory()
    assert json.loads((p.ROOT / "pivot-phrase-inputs.json").read_text()) == p.spec()
    for x, y in p.pairs():
        assert frozenset(x[:-1]) not in seen and x[:-1] == y[:-1]
        assert frozenset(x) not in full and frozenset(y) not in full
        seen.add(frozenset(x[:-1]))
        full.update(map(frozenset, (x, y)))
    assert len(full) == 3264
    assert all(len(p.layout(k)) == 16 for k in range(3))
    for a, b in zip(p.anchor.TASKS, (p.PHRASES[0], p.PHRASES[-1]), strict=True):
        assert a[0] == p.anchor.TASKS[0][0].replace("copy", b[0]).replace("Reply", b[1])


def test_matched_common_changes_include_ties_and_inverted_order():
    t = pytest.importorskip("torch")
    from experiments.cale.pivot_phrase_gpu import corners

    gains = t.tensor([[1, 1.5, 1, 1], [1, 1, 1, 1], [1, 0.5, 1, 1]], dtype=t.bfloat16)
    grid = corners(gains)
    for k, i in (("both2", 1), ("both4", 3)):
        assert grid[k][:, 1].equal(gains[:, i]) and grid[k][:, 3].equal(gains[:, i])
    assert grid["native"].equal(gains)


def test_clockwise_control_sign_and_stream_indices():
    t = pytest.importorskip("torch")
    from experiments.cale.pivot_phrase_gpu import coordinates, v

    raw = t.zeros(2, 1, 8192, dtype=t.bfloat16)
    raw[:, 0, 4096:4098] = t.tensor([4, 8])
    w = t.zeros(4, 8192, dtype=t.bfloat16)
    w[1, 4096] = 2
    rec = coordinates(raw, v.changes(w)[0])
    assert rec["block"][0] == [[0, 0, 2, 0], [0, 0, 4, 0]]
    assert rec["logits"]["minus"][0] == [0, -2, 0, 4]
