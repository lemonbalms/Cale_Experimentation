import pytest

from experiments.cale import pivot_split as p


def test_split_independent_pairs_and_entrypoints():
    assert (
        p.frozen()["plan"]
        == "ceccbd233b7276ff5c11389c47aa165d67e780aecc5fe6fd54d86d44dfc54e9d"
    )
    old, seen = p.history()
    for group, n in zip(p.samples(), (16, 24, 24), strict=True):
        assert len(group) == 4 * n
        for i, (a, b) in enumerate(group):
            assert a[:3] == b[:3] and a[-1] + b[-1] == p.PAIRS[i // n]
            assert frozenset(a[:3]) not in seen
            seen.add(frozenset(a[:3]))
            for word in [a, b]:
                assert len(set(word)) == 4 and frozenset(word) not in old
                old.add(frozenset(word))
    for name in p.GROUPS:
        s = p.Study(name)
        assert s.LAYERS == p.LAYERS and len(s.I) == 16 and s.I["undo"] == 15
        assert all(
            s.metadata(j)["pairs"] == [g[j::3] for g in p.samples()[1:]]
            for j in range(3)
        )


def test_exchange_and_physical_endpoints_are_the_same():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_split_gpu as m

    t.manual_seed(338)
    g = m.g
    rec = m.Recorder()
    w = t.randn(2048, 4096, dtype=t.bfloat16)
    rec.weights = m.variants(w, w.clone())
    with pytest.raises(ValueError, match="projection source"):
        m.variants(w, -w)
    for name, ids in p.BLOCKS.items():
        variant = g.heads(rec.weights[name])
        assert not variant[:, ids].any()
        rest = [i for i in range(32) if i not in ids]
        assert variant[:, rest].equal(g.heads(w)[:, rest])
    x = t.randn(4, 2, 4096, dtype=w.dtype).repeat(16, 1, 1)
    y = g.linear(x, w)
    a, b = {}, {}
    u = g.physical(p.Study("split"), x, y, rec, a)
    m.stamp(g.pack(u)[:, :, :, -1], a, (0, 13, 14))
    edited = m.transplant((x,))
    z = g.heads(g.pack(edited[0])[:, :, :, -1])
    for j, k in [(2, "off"), (4, "h18"), (5, "h19"), (6, "other")]:
        for i in range(32):
            assert z[j, :, :, i].equal(z[0 if i not in p.BLOCKS[k] else 1, :, :, i])
    assert z[1].equal(z[0].flip(0)) and z[3, :, :, 18:20].equal(z[0, :, :, 18:20])
    assert z[3, :, :, :18].equal(z[1, :, :, :18])
    v = m.replace(edited, g.linear(edited[0], w), rec.weights, b)
    assert a["endpoints"] == b["endpoints"] and len(set(a["endpoints"])) == 3
    assert v[:, :-1].equal(y[:, :-1]) and g.pack(v)[1].equal(g.pack(v)[13])
    x[9, 0] *= -1
    with pytest.raises(ValueError, match="native history"):
        m.transplant((x,))


def test_undo_native_filter_requires_checkpoint_replay():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_split_gpu as m

    x = t.randn(64, 4100, 2)
    out, stats = m.native(1, {"restore": 1}, 4, x, lambda k, h: k * h)
    assert (
        out.equal(x) and stats.shape == (16, 2, 2, 3) and not stats[..., [0, 2]].any()
    )
    with pytest.raises(ValueError, match="intact filter"):
        m.native(1, {"restore": 2}, 4, x, lambda k, h: k * h)
