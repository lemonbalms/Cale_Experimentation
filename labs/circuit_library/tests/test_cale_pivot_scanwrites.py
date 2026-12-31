import json

import pytest

from experiments.cale import pivot_scanwrites as p


def test_sets_complements_and_costs():
    assert p.spec() == json.loads(
        (p.ROOT / "pivot-scanwrites-inputs.json").read_bytes()
    )
    assert (
        len(set(json.loads((p.ROOT / "pivot-scanwrites-tokens.json").read_bytes())))
        == 3
    )
    new = {
        frozenset(w)
        for s in p.stems()
        for k in (0, 2)
        for w in p.diction.prev.variants(s)[k]
    }
    assert len(new) == 384 and new.isdisjoint(p.prev.archive()[2])
    assert new.isdisjoint(
        frozenset(w) for s in p.prev.stems() for w in p.prev.panels(s)
    )
    assert set(p.ROUTES) == set(p.EXACT) | {(-k, -k) for k in p.ROTATED}
    assert len(set(p.ARMS)) == len(p.ARMS) == 102
    assert all((k, k) in p.EXACT for k in p.ROTATED)
    assert all((a ^ 63, b ^ 63) in p.EXACT for a, b in p.EXACT)
    for m in p.GRID.values():
        assert len(set(m)) == 16
        for i, (a, b) in enumerate(m):
            assert m[15 - i] == (63 ^ a, 63 ^ b)
    assert p.CALLS[-6:] == (192, 192, 2816, 2560, 3584, 3328)


def test_swap_restore_and_rotate_each_field():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_scanwrites_gpu as g

    t.manual_seed(761)
    low = {k: t.randn(2, 64, 4, 8).bfloat16() for k in ("k", "v", "g", "beta")}
    high = {k: t.randn_like(z) for k, z in low.items()}
    lo, hi = g.gather(low), g.gather(high)
    for mask in range(64):
        out = g.set_rows(low, hi, mask)
        back = g.set_rows(out, lo, mask)
        for key, value in low.items():
            assert t.equal(value, back[key])
            assert t.equal(out[key][:, 63], value[:, 63])
            assert t.equal(out[key][:, :61], value[:, :61])
        for j, v in enumerate(g.gather(out)):
            assert t.equal(v, hi[j] if mask & (1 << j) else lo[j])
    for a, b in zip(lo, hi, strict=True):
        result, norm = g.rotate(a.float(), b.float())
        assert (
            abs((result - a).double().flatten() @ (b.float() - a).double().flatten())
            < 1e-4
        )
        assert t.allclose(norm[0], norm[1], rtol=1e-6)
