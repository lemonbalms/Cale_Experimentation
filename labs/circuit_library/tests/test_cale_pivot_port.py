import pytest

from experiments.cale import pivot_port as p


def test_balanced_unseen_stems_and_calibration_partition():
    seen, used = p.f.d.history()
    for pair in p.f.d.pairs() + p.f.pairs():
        seen.add(frozenset(pair[0][:4]))
        used.update(map(frozenset, pair))
    for i, (a, b) in enumerate(p.pairs()):
        assert frozenset(a[:4]) not in seen
        assert {a[-1], b[-1]} == set(p.PANELS[i // 72]) and a[:-1] == b[:-1]
        assert all(len(set(s)) == 5 and frozenset(s) not in used for s in (a, b))
        seen.add(frozenset(a[:4]))
        used.update(map(frozenset, (a, b)))
    assert len(p.pairs()) == 144
    for frame in p.FRAMES:
        rows = [r for j in range(3) for r in p.layout(j) if r["frame"] == frame]
        assert sorted(w for r in rows for w in r["words"][:48]) == sorted(
            w for pair in p.pairs() for w in pair
        )
        assert all(
            len(r["words"]) == 64 and all(w[-1] in "JK" for w in r["words"][48:])
            for r in rows
        )


def test_swap_the_actual_write_not_the_whole_state():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_port_gpu as g

    x = t.randn(64, 32, dtype=t.bfloat16)
    v = t.randn(64, 8, dtype=t.bfloat16)
    gains = t.rand(64, 4, dtype=t.bfloat16)
    states, metadata = g.variants(x, v, gains)
    for k in range(64):
        donor = k ^ 1
        for key, a, b in [
            ("clean", k, k),
            ("undo", k, k),
            ("pair", donor, donor),
            ("value", donor, k),
            ("gain", k, donor),
        ]:
            expected = x[k] + t.outer(gains[b], v[a]).flatten()
            assert states[key][k].equal(expected)
    for k in ("pair", "other"):
        motion = states[k].double() - states["clean"].double()
        assert motion.square().sum(1).equal(metadata[:, 0])
