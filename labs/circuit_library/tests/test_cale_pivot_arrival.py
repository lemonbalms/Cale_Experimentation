import json

import pytest

from experiments.cale import pivot_arrival as p


def test_disjoint_holdout_and_exhaustive_coverage():
    assert p.spec() == json.loads((p.ROOT / "pivot-arrival-inputs.json").read_bytes())
    tokens = json.loads((p.ROOT / "pivot-arrival-tokens.json").read_bytes())
    assert len(tokens) == 4 and all(len(row) == 3 for row in tokens)
    assert len({t for batch in tokens for t in batch}) == 12
    groups = {frozenset(q) for s in p.stems() for pair in p.layouts(s) for q in pair}
    assert (
        len(p.stems()) == 768 and len(groups) == 1536 and groups.isdisjoint(p.used()[2])
    )
    pairs = [p.Panel(0, c).words(n) for c in range(4) for n in (0, 12)]
    assert len({frozenset(w) for pair in pairs for rows in pair for w in rows}) == 768
    assert set(p.PARTS.values()) == set(range(16))
    assert len(p.MODES) == 27 and len(set(p.ARMS)) == 112
    assert len(p.COMPARISONS) == len(set(p.COMPARISONS)) == 30
    assert p.CALLS[34:] == (320, 448, 3776, 3648, 3776, 3648)
    assert all(
        p.MODES[name] == ("v62", "k61", "v61")
        for name in (*p.PARTS, "prefix", "carry", "rot11")
    )


def test_cross_keeps_only_the_requested_position():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_arrival_gpu as g

    a = t.zeros(2, 64, 8)
    b = a.clone()
    b[:, 61:] = t.arange(24).reshape(3, 8)
    x = g.cross(a, b)
    assert x[:, :63].equal(a[:, :63]) and x[:, 63].equal(b[:, 63])
    assert g.cross(x, a).equal(a) and not a.any()
    assert g.cross(b, a)[:, 61:63].equal(b[:, 61:63])
    b[:, 60] += 1
    with pytest.raises(ValueError):
        g.cross(a, b)


def test_replay_rounds_after_each_write_and_uses_opposite_sources():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_arrival_gpu as g

    base = t.full((2, 8), 256, dtype=t.bfloat16)
    a = [t.full_like(base, k) for k in (1, 1, -256, 1)]
    b = [t.full_like(base, k) for k in (3, 4, -250, -1)]
    assert (g.replay(base, a, b, 0) == 1).all()
    assert (sum([base.double(), *a]) == 3).all()
    for m in range(16):
        z = g.replay(base, a, b, m)
        test = base.clone()
        for j in range(4):
            test += b[j] if m & (1 << j) else a[j]
        assert z.equal(test) and z.equal(g.replay(base, b, a, 15 - m))
    with pytest.raises(ValueError):
        g.replay(base, a, b, 16)
    with pytest.raises(ValueError):
        g.replay(base, a, b[:-1], 0)
