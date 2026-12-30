"""Held-out stems, calibration solve, single-input challenge and component integrity."""

import json

import pytest

from experiments.cale import pivot_oak as p


def test_new_stems_are_disjoint_from_the_calibration_set():
    assert p.spec() == json.loads((p.ROOT / "pivot-oak-inputs.json").read_bytes())
    seen, full, middle = p.history()
    assert len(middle) == 1056 and len(p.pairs()) == 288
    assert len({frozenset(w[1:5]) for w, _ in p.pairs()}) == 96
    for j, (a, b) in enumerate(p.pairs()):
        assert a[:-1] == b[:-1] and set(a[-1] + b[-1]) == set(p.PANELS[j // 96])
        assert a[1:5] == p.pairs()[j % 96][0][1:5]
        for w in [a, b]:
            assert frozenset(w[1:5]) not in middle and frozenset(w) not in full
            assert not {frozenset(w[:-1]), frozenset(w[1:])} & seen


def test_solve_minimizes_drift_while_enforcing_channel_removal():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_oak_fit as m

    rng = t.Generator().manual_seed(453)

    def sample(*n):
        return t.randn(*n, generator=rng, dtype=t.float64)

    x = sample(300, 64)
    d = t.nn.functional.normalize(sample(64), dim=0)
    u, r = m.solve(x, d)
    z = r @ u
    assert (u @ d).item() == pytest.approx(1.0)
    assert t.allclose(z, (z @ d) * d)
    assert u @ r @ u <= d @ r @ d
    row = (-d + sample(64) * 0.1).bfloat16()
    rows, undo, info = m.fit(row, d, x[:150], x[150:])
    assert t.equal((rows.float() + undo).bfloat16(), row.expand_as(rows))
    assert t.allclose(rows[:3].double() @ d, t.zeros(3, dtype=t.float64), atol=0.01)
    realized = rows.double() - row.double()
    assert (realized[5:] @ realized[2]).abs().max() < 0.01
    assert abs(info["along"][3] + 0.5 * info["projection"]) < 0.01
    assert info["counts"] == [150, 150]


def test_challenge_is_partner_independent_and_pair_complements_cover_all_streams():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_oak_gpu as m

    x = t.randn(8, 8192, dtype=t.bfloat16)
    d = t.nn.functional.normalize(t.arange(8192, dtype=t.float64), dim=0)
    u = m.pulse(x, d)
    assert t.equal(u[:1], m.pulse(x[:1], d))
    v = m.a.streams(x, u, p.MASKS["pair"])
    other = m.a.streams(x, u, p.MASKS["other"])
    assert t.equal(v, m.a.streams(u, x, 6))
    assert t.equal(other, m.a.streams(u, x, 9))
    assert t.equal(v[:, :2048], u[:, :2048]) and t.equal(v[:, -2048:], u[:, -2048:])
    assert t.equal(v[:, 2048:-2048], x[:, 2048:-2048])


def test_separately_saved_component_restores_and_detects_invalid_delta():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_oak_gpu as m

    h = t.nn.Linear(64, 40, bias=False, dtype=t.bfloat16)
    original = h.weight.detach().clone()
    row = -original[34]
    undo = original[34].float() - row.float()
    with m.component(h, 34, row, undo):
        assert h.weight[34].equal(row)
    assert h.weight.equal(original)
    with (
        pytest.raises(ValueError, match="component recovery"),
        m.component(h, 34, row, undo * 0),
    ):
        pass
    assert h.weight.equal(original)
    with pytest.raises(RuntimeError), m.component(h, 34, row, undo):
        raise RuntimeError()
    assert h.weight.equal(original)
