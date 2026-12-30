import pytest

from experiments.cale import pivot_ferry as p


def test_unseen_same_stem_pairs_and_no_panel_reuse():
    seen, used = p.d.history()
    for pair in p.d.pairs():
        seen.add(frozenset(pair[0][:4]))
        used.update(map(frozenset, pair))
    for i, (x, y) in enumerate(p.pairs()):
        assert x[:-1] == y[:-1] and {x[-1], y[-1]} == set(p.PANELS[i // 96])
        assert frozenset(x[:-1]) not in seen
        assert all(len(set(t)) == 5 and frozenset(t) not in used for t in [x, y])
        seen.add(frozenset(x[:-1]))
        used.update(map(frozenset, [x, y]))
    assert len(p.pairs()) == 192
    for f in p.FRAMES:
        rows = [r for j in range(3) for r in p.layout(j) if r["frame"] == f]
        assert all(len(r["words"]) == 64 for r in rows)
        assert sorted(w for r in rows for w in r["words"]) == sorted(
            w for pair in p.pairs() for w in pair
        )


def test_natural_swap_touches_only_prescribed_heads_and_token():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_ferry_gpu as g

    x = t.randn(64, 64, 4096, dtype=t.bfloat16)
    for ids in p.HEADS.values():
        y = g.swap(x, ids)
        assert g.swap(y, ids).equal(x)
        assert y[:, :-1].equal(x[:, :-1])
        for j in range(32):
            z = x[:, -1].unflatten(-1, (32, 128))[:, j]
            assert (
                y[:, -1]
                .unflatten(-1, (32, 128))[:, j]
                .equal(z[t.arange(64) ^ 1] if j in ids else z)
            )


def test_joint_and_separate_mediators_preserve_other_coordinates_and_dose():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_ferry_gpu as g

    def draw():
        return t.randn(64, 512, dtype=t.bfloat16)

    x = {"gate": draw(), "up": draw()}
    y = {"gate": draw(), "up": draw()}
    c = {"input": x["gate"] * x["up"]}
    for k in p.COMPONENTS[:-1]:
        i = 186 if k == "gate186" else 241
        edited = g.replace(c, x, y, k)
        expected = c["input"].clone()
        gate = x["gate"] if k == "up" else y["gate"]
        up = y["up"] if k in ("up", "both") else x["up"]
        expected[:, i] = gate[:, i] * up[:, i]
        assert edited.equal(expected)
    original = draw()
    target = original + draw() * 0.01
    mirror, stats = g.reflect(original, target)
    assert (
        (target.float() - original.float())
        .abs()
        .equal((mirror.float() - original.float()).abs())
    )
    assert not mirror.equal(target)
    assert stats[:, 0].ge(stats[:, 1].abs()).all()
    assert g.reflect(original, original)[0].equal(original)
