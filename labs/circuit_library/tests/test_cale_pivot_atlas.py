"""Reserved N-only source, disjoint test sets and one-vector readout."""

import json
from collections import Counter

import pytest

from experiments.cale import pivot_atlas as p


def test_no_reuse_and_three_balanced_replicates_of_training_only():
    excluded, prior = p.inventory()
    seen = set()
    fit, a, b = p.panels()
    assert p.spec() == json.loads((p.ROOT / "pivot-atlas-inputs.json").read_text())
    for panel, n in ((fit, 32), (a, 96), (b, 96)):
        stems = {frozenset(q[0][:4]) for q in panel}
        assert len(stems) == n and stems.isdisjoint(excluded | seen)
        seen.update(stems)
        for j, q in enumerate(panel):
            assert len({w[:4] for w in q}) == 1
            assert all(len(set(w)) == 5 and frozenset(w) not in prior for w in q)
            letters = "".join(w[-1] for w in q)
            if n == 32:
                assert letters[0] == "N" and set(letters) == set(p.TRAIN[j % 3])
            else:
                assert set(letters) == set(p.FAMILIES[j % 2])
    ids = Counter(i for job in range(3) for i in p.assigned(job))
    assert ids == {k: 3 if k < 96 else 1 for k in range(480)}
    with pytest.raises(ValueError):
        p.assigned(-1)


def test_grid_prefix_reuse_requires_equal_routing_and_inputs():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_atlas_gpu as g

    gen = t.Generator().manual_seed(376)

    def rand(*shape):
        return t.randn(*shape, generator=gen)

    mod = g.Grid(g.st.Experts(rand(256, 6, 4), rand(256, 4, 3)))
    x = rand(256, 4).repeat(16, 1)
    x[63::64] = rand(64, 4)
    idx = t.randint(0, 256, (256, 8), generator=gen).repeat(16, 1)
    w = rand(256, 8).repeat(16, 1)
    full = mod(x, idx, w)
    mod.repeated = True
    assert full.equal(mod(x, idx, w))
    idx[0, 0] += 1
    with pytest.raises(ValueError, match="causal prefix"):
        mod(x, idx, w)


def test_calibrated_directions_only_change_the_shared_component():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_atlas_gpu as g

    gen = t.Generator().manual_seed(376)

    def rand(*shape):
        return t.randn(*shape, generator=gen)

    values = {c: [rand(2, 64) for _ in range(32)] for c in p.LETTERS}
    v, length, meta = g.calibrate(values)
    assert v.shape == (8, 2, 64) and t.allclose(v.norm(dim=-1), t.ones(8, 2))
    assert len(meta["unit"]) == 64
    cache = {
        k: rand(16, 4, d).bfloat16()
        for k, d in [
            ("shared", 64),
            ("gate", 1),
            ("expert", 64),
            ("gain", 4),
            ("state", 256),
        ]
    }
    for arr in cache.values():
        arr[11] = arr[1]
        arr[14] = arr[1]
        arr[15] = arr[0]

    def read(i, z):
        vec = cache["expert"][i] + t.sigmoid(cache["gate"][i]) * z
        return cache["state"][i] + (
            vec[:, None, :] * cache["gain"][i][:, :, None]
        ).flatten(1)

    z = cache["shared"]
    ref = t.stack([read(i, z[0 if i == 11 else i]) for i in range(16)])
    y, stats = g.transplant(cache, ref, v[:4], length)
    y = g.pack(y)
    assert y[7].equal(read(0, z[1]))
    raw = z[2].float() - z[0].float()
    direction = raw / raw.norm(dim=-1, keepdim=True)
    magnitude = (z[1].float() - z[0].float()).norm(dim=-1, keepdim=True)
    local_scale = t.tensor(stats["local_report"]["scale"])[:, None]
    assert y[8].equal(
        read(0, (z[0].float() + direction * magnitude * local_scale).bfloat16())
    )
    assert y[4].equal(read(2, z[0]))
    assert y[6].equal(read(12, z[0]))
    for i, direction in enumerate((v[:4, 0], v[:4, 1], -v[:4, 0])):
        scale = t.tensor(stats["scale"][i])[:, None]
        expected = (z[0].float() + direction * length * scale).bfloat16()
        assert y[9 + i].equal(read(0, expected))
    assert y[14].equal(y[1]) and y[15].equal(y[0])
    assert all(abs(x / length - 1) < 0.03 for group in stats["lengths"] for x in group)
    ref[11].add_(100)
    with pytest.raises(ValueError, match="39 replay"):
        g.transplant(cache, ref, v[:4], length)


def test_rounded_length_matches_without_rotating_or_using_scores():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_atlas_gpu as g

    gen = t.Generator().manual_seed(314)
    origin = (5 * t.randn(4, 2048, generator=gen)).bfloat16()
    v = t.nn.functional.normalize(t.randn(3, 4, 2048, generator=gen), dim=-1)
    y, stats = g.inject(origin, v, t.tensor(0.8))
    raw = t.tensor(stats["unadjusted"])
    got = t.tensor(stats["lengths"])
    assert (abs(raw / 0.8 - 1) > 0.03).any()
    assert (abs(got / 0.8 - 1) < 0.03).all()
    assert (abs(got - 0.8) <= abs(raw - 0.8)).all()
    assert y.equal(
        (origin.float() + 0.8 * v * t.tensor(stats["scale"])[..., None]).bfloat16()
    )
