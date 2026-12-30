import json

import pytest

from experiments.cale import pivot_ruler as p


def test_history_and_all_donors_disjoint():
    assert p.spec() == json.loads((p.ROOT / "pivot-ruler-inputs.json").read_text())
    seen, full = p.history()
    rows = p.pairs()
    assert len(rows) == 288 and len({frozenset(x[:-1]) for x, _ in rows} - seen) == 288
    assert len({frozenset(x) for row in rows for x in row} - full) == 576
    for job in range(3):
        for i, (words, frame) in enumerate(p.layout(rows, job)):
            assert len(words) == 64 and frame == p.FRAMES[i % 8]
            assert all(
                x[:-1] == y[:-1] and {x[-1], y[-1]} == set(p.PANELS[i // 8])
                for x, y in zip(words[::2], words[1::2], strict=True)
            )


def test_exchange_is_centered_and_donor_only_supplies_length():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_ruler_gpu as g

    a = t.tensor([[4.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    b = t.tensor([[0.0, 4.0], [0.0, -4.0], [1.0, 1.0], [1.0, 1.0]])
    x, h = g.interventions(a, b, b, a, 0)
    assert x["large"][:2].tolist() == [[5.0, 1.0], [-1.0, 1.0]]
    assert x["both"][:2].tolist() == [[2.0, 5.0], [2.0, -3.0]]
    assert x["direction"][:2].tolist() == [[2.0, 3.0], [2.0, -1.0]]
    assert x["length"][:2].tolist() == [[6.0, 1.0], [-2.0, 1.0]]
    assert x["clip"].equal(x["large"]) and x["foreign"].equal(x["half"])
    for k in ("plus", "minus"):
        assert h[k][0][1:] == [h["half"][0][1], 0.0]
    for k in x:
        assert x[k][2:].equal(a[2:])
    assert x["native"].equal(a)
