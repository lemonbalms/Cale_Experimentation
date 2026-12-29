import pytest

from experiments.cale import pivot_permute as p


def test_only_the_assigned_addresses_move():
    assert (
        p.frozen()["plan"]
        == "dcaf5815e8681dd445b6701eb85f7b9b04184c11eb21fae0bb3005eba05e0267"
    )
    known = {frozenset(w) for panel in p.PAST for w in panel}
    assert len(known) == 6168
    for g in p.panels():
        for pair in g:
            assert len(set("".join(pair))) == 8
            for word in pair:
                assert frozenset(word) not in known
                known.add(frozenset(word))
                for order in p.ORDERS:
                    after = p.change(word, order)
                    assert p.change(after, order) == word
                    assert [i for i in range(4) if word[i] != after[i]] == (
                        [0, 3] if order == "ends" else [1, 2]
                    )
                    for op in p.OPS:
                        src = after if op.startswith("changed") else word
                        assert (
                            src[-1 if op.endswith("last") else 0]
                            == word[3 * p.target(op, order)]
                        )
    assert len(known) == 6552


def test_distinct_source_cues_and_both_undo_paths():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_permute_gpu as g

    x = torch.arange(256).reshape(4, 64)
    assert (
        g.expand(x, 2).tolist()
        == [4, 5, 68, 69, 132, 133, 196, 197] + [4, 5, 68, 69] * 14
    )
    torch.manual_seed(405)
    y = g.expand(torch.randn(4, 64, 10, 8), 3)

    def conv(a, x):
        return x + a * x.roll(1, -1) + 0.5 * x.roll(2, -1)

    z, delta, audit = g.intervene(1.0, {"lag1": 0.0, "restore": 1.0}, 2, y, conv)
    assert delta.shape == (6, 2, 2) and delta.min() > 0
    assert audit.shape == (4, 2, 2, 2, 4)
    assert torch.equal(z[:8], conv(1, y[:8]))
    for i, name in enumerate(p.OPS):
        ids = [2, 2, 0, 0]
        true = y[:4].clone()
        true[:, 2:, -3] = y[[k + (i // 2) * 4 + i % 2 for k in ids], 2:, -3]
        swap = g.pack(z)[p.I[name + ".swap"]].flatten(0, 1)
        assert torch.equal(swap[..., -2], conv(1, true)[..., -2])
    g.validate(z.transpose(1, 2))
    with pytest.raises(ValueError, match="lag deletion"):
        g.intervene(1.0, {"lag1": 1.0, "restore": 1.0}, 2, y, conv)
