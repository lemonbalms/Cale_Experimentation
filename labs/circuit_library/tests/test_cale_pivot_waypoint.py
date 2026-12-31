"""Shape, pairing, BF16 tile order and causal prefix invariants."""

import json

import pytest

from experiments.cale import pivot_waypoint as p


def test_sealed_fresh_lists_and_singleton_cues():
    stems = p.stems()
    assert len(stems) == 192

    def tokens(s):
        return {
            frozenset(w) for z in s for pair in p.prev.prev.variants(z) for w in pair
        }

    assert len(tokens(stems)) == 4 * len(stems)
    assert tokens(stems).isdisjoint(tokens([*p.prev.stems(), *p.prev.prev.stems()]))
    for j in range(2):
        part = p.Shard(j)
        assert json.loads((p.ROOT / part.inputs).read_bytes()) == part.spec()
        for i in range(24):
            assert part.words(i) == part.words(i ^ 2) == part.words(i ^ 1)
            assert part.rival(i) == part.rival(i ^ 2)
            if part.indices(i)[1] != 1:
                assert [list(s) for s in part.rival(i)] == [
                    [w[part.position(i ^ 1)] for w in pair] for pair in part.words(i)
                ]


def test_frozen_route_count():
    assert len(set(p.ARMS)) == len(p.ARMS) == 106
    assert len(set(p.KEYS)) == len(p.KEYS) == 479
    assert p.TAILS == 206928 < p.FAMILY
    for label in p.ARMS[2:]:
        i, key, side, way = label.split(".")
        assert (int(i), key) in p.PATCHES and side in ("put", "back")
        if way != "open":
            assert key in ("word", "late") and int(i) < 35


def test_expert_packing_inverts_route_order_without_losing_overflow():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_waypoint_grid as g

    rng = torch.Generator().manual_seed(100)
    for n in (1, 64, 1600, 4096):
        idx = torch.randn(n, 256, generator=rng).topk(8).indices
        idx[:, 0] = 0
        ids, tokens, undo = g.tiles(idx)
        assert len(set(undo.tolist())) == n * 8
        assert torch.equal(ids[undo // 64], idx.flatten())
        assert torch.equal(tokens.flatten()[undo], torch.arange(n).repeat_interleave(8))
        assert tokens.shape == (len(ids), 64)


def test_compact_restores_every_arm_and_rejects_noncausal_changes():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_waypoint_prefix as w

    a = (
        torch.arange(64 * 5, dtype=torch.float32)
        .view(1, 64, 5)
        .expand(8, -1, -1)
        .clone()
    )
    b = a.clone()
    b[:, 18:] += 11
    for key, sites in p.SITES.items():
        y = w.replace(a, b, sites)
        assert torch.equal(w.replace(y, a, sites), a)
        assert torch.equal(
            w.replace(b, a, sites),
            w.replace(a, b, tuple(i for i in range(64) if i not in sites)),
        )
        y[:, max(40, min(sites)) :] += torch.arange(8)[:, None, None]
        assert torch.equal(y, w.restore(w.compact(y, a, key), a, key))
        y[:, 0] += 1
        with pytest.raises(ValueError, match="earlier residual"):
            w.compact(y, a, key)


def test_both_runners_read_in_the_same_order():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_waypoint_prefix as w

    ids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    values = torch.tensor([[4.0, 0, 3, 1], [5.0, 2, 0, 4]])
    assert w.scores(values, ids).tolist() == [
        [4, 0, 0, 2, 4, 3, 3, 1],
        [5, 2, 0, 3, 5, 4, 0, 4],
    ]
