"""Check held-out coverage, signed counterfactuals, message masks and restoration."""

import json

import pytest

from experiments.cale import pivot_maple as p


def test_disjoint_stems_and_fixed_edit_grid():
    assert p.spec() == json.loads((p.ROOT / "pivot-maple-inputs.json").read_bytes())
    seen, full, middle = p.history()
    assert len(middle) == 864 and len({tuple(x) for x in p.pairs()}) == 288
    assert len({frozenset(a[1:5]) for a, b in p.pairs()}) == 96
    for a, b in p.pairs():
        assert a[:-1] == b[:-1] and a[-1] != b[-1]
        for w in (a, b):
            assert frozenset(w[1:5]) not in middle and frozenset(w) not in full
            assert frozenset(w[:-1]) not in seen and frozenset(w[1:]) not in seen
    assert all(len(p.arms(k)) == len(set(p.arms(k))) for k in (p.NATIVE, *p.SOURCES))


def test_signed_and_rotated_edits_are_isolated_on_exception():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_maple_gpu as m

    a, b = t.tensor([1.0, -4.0, 2.0, -3.0, 0.0]), t.tensor([-7.0, -3.0, 1.0, 0.0, -5.0])
    s = m.signed(a, b)
    assert s["sign"].tolist() == [-1.0, -4.0, 2.0, 3.0, 0.0]
    assert s["size"].tolist() == [7.0, -3.0, 1.0, 0.0, 5.0]
    h = t.nn.Linear(6, 8, bias=False)
    x = h.weight.detach().clone()
    with pytest.raises(RuntimeError), m.turn(h, 2):
        assert t.equal(h.weight[:, 2], m.rotate(x[:, 2])) and t.equal(
            h.weight[:, 3:], x[:, 3:]
        )
        raise RuntimeError()
    assert h.weight.equal(x)


def test_every_mixed_term_and_matched_input():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_maple_gpu as m

    def row(n):
        return {
            k: t.full((2, 4 if k in ("carry", "attention") else 2), n + j)
            for j, k in enumerate(p.MESSAGES)
        }

    a, b = row(1), row(11)
    for i in range(32):
        c, h, r, s, g = [1 + j + 10 * ((i >> j) & 1) for j in range(5)]
        assert (m.mix(a, b, i) == c + h + (r + s) * g).all()
    x = t.arange(24, dtype=t.double).reshape(3, 8)
    d = t.arange(8, dtype=t.double)
    delta = m.adjust(x, d, 1.5)
    assert t.allclose((x + delta) @ d, t.full((3,), 1.5, dtype=t.double))
    assert t.allclose(m.rotate(delta) @ d, t.zeros(3, dtype=t.double), atol=1e-9)
    assert t.allclose((x + 3 + delta) @ d, (x + delta) @ d + 3 * d.sum())
