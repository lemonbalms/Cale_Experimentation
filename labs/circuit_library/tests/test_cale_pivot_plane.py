"""Independent native projections, held-out stems and exact reassembly."""

import json

import pytest

from experiments.cale import pivot_plane as p


def test_freeze_includes_calibration_and_no_prior_test_recipient():
    seen, used = p.prev.inventory()
    for panel in p.prev.panels():
        for q in panel:
            seen.add(frozenset(q[0][:4]))
            used.update(map(frozenset, q))
    train, a, b = p.panels()
    assert train == p.prev.panels()[0]
    assert p.spec() == json.loads((p.ROOT / "pivot-plane-inputs.json").read_text())
    for panel in (a, b):
        assert len(panel) == 192
        for j, q in enumerate(panel):
            stem = frozenset(q[0][:4])
            assert len(stem) == 4 and stem not in seen
            assert {w[-1] for w in q} == set(p.FAMILIES[j // 96])
            assert len({w[:4] for w in q}) == 1
            assert all(len(set(w)) == 5 and frozenset(w) not in used for w in q)
            seen.add(stem)
            used.update(map(frozenset, q))
    assert sorted(i for j in range(3) for i in p.assigned(j) if i >= 96) == list(
        range(96, 480)
    )


def test_clean_projection_is_independent_of_the_test_answer_and_restores_state():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_plane_gpu as g

    gen = t.Generator().manual_seed(378)

    def rand(*dims):
        return t.randn(*dims, generator=gen)

    means = rand(8, 128)
    directions = t.nn.functional.normalize(rand(8, 2, 128), dim=-1)
    fitted, shape = g.fit(means, directions)
    assert len(shape) == 2
    with pytest.raises(ValueError, match="rank"):
        g.fit(t.zeros_like(means), directions)
    z = rand(4, 128)
    for i, (center, q, templates) in enumerate(fitted):
        y, d, decoder = g.interventions(z, fitted[i])
        assert y.shape == (16, 4, 128) and decoder.shape == (4, 4, 4)
        assert t.allclose(center, means[i * 4 : i * 4 + 4].mean(0))
        assert t.allclose(d[..., 0], d[..., 1], atol=1e-4)
        for j in (0, 2):
            identity = t.eye(z.shape[-1]) - q[j] @ q[j].T
            for r in range(4):
                new = y[4 * j + r]
                assert t.allclose((new - z) @ identity, t.zeros_like(z), atol=2e-6)
                expected = z.roll(-r, 0) if r else center.expand_as(z)
                assert t.allclose((new - expected) @ q[j], t.zeros(4, 3), atol=2e-6)
        perm = t.tensor([2, 0, 3, 1])
        other, _, read = g.interventions(z[perm], fitted[i])
        assert t.allclose(other[0], y[0, perm])
        assert t.allclose(read, decoder[:, perm], atol=1e-5)
    x = z.bfloat16()
    cache = {
        k: rand(4, n).bfloat16()
        for k, n in (("state", 512), ("gate", 1), ("expert", 128), ("gain", 4))
    }
    repeated = x.expand(16, -1, -1)
    assert g.states(cache, repeated).equal(g.states(cache, x).expand(16, -1, -1))
    fixed, dose = g.match(x, x.expand(4, -1, -1), t.zeros(4, 4, 128))
    assert not dose.any() and fixed.equal(x.expand_as(fixed))
