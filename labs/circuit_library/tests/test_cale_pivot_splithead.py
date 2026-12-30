import pytest

from experiments.cale import pivot_splithead as p


def test_both_panels_use_new_stems_and_match_all_three_prompts():
    f = p.prev.prev.f
    _, seen = f.d.history()
    for row in f.d.pairs() + f.pairs() + p.prev.prev.pairs():
        seen.update(map(frozenset, row))
    pairs = p.pairs()
    assert len(pairs) == 192
    assert len({frozenset(word) for row in pairs for word in row}) == 384
    for i, (x, y) in enumerate(pairs):
        assert x[:-1] == y[:-1] and len(x) == len(y) == len(set(x)) == len(set(y)) == 6
        assert {x[-1], y[-1]} == set(p.PANELS[i // 96])
        assert frozenset(x[:-1]) not in seen
        seen.add(frozenset(x[:-1]))
    for worker in range(3):
        for row in p.layout(worker):
            begin = 96 * p.PANELS.index(row["panel"])
            assert row["words"] == [
                x for pair in pairs[begin + worker : begin + 96 : 3] for x in pair
            ]
    assert len(p.ARMS) == len(set(p.ARMS)) == 6 + 4 * len(p.SINGLES)


def test_head_and_complement_reconstitute_full_value_transfer():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_splithead_gpu as g

    x = t.randn(64, 64, 4096, dtype=t.bfloat16)
    whole = g.exchange(x, "all")
    assert g.exchange(x, "undo").equal(x)
    for head in p.SINGLES:
        z = g.exchange(x, f"h{head}")
        assert z[:, :-1].equal(x[:, :-1])
        assert g.exchange(z, f"rest{head}").equal(whole)
    z = t.zeros(64, 8192, dtype=t.bfloat16)
    a = t.randn_like(z)
    u, _ = g.turn.rotate(z, a, side="positive")
    v, _ = g.turn.rotate(z, a, side="negative")
    assert u.equal(-v)
    assert (a.float() * u.float()).sum(-1).abs().max() < 1e-3
