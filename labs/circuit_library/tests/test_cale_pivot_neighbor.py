"""Fresh pairing, matched competitors and strict vocabulary ranking."""

import json

import pytest

from experiments.cale import pivot_neighbor as p


def test_new_stems_and_token_offsets():
    def groups(seq):
        return {
            frozenset(w)
            for s in seq
            for pair in p.prev.prev.prev.variants(s)
            for w in pair
        }

    used = groups(p.prev.stems() + p.prev.prev.stems() + p.prev.prev.prev.stems())
    assert len(p.stems()) == 192 and len(groups(p.stems())) == 768
    assert not groups(p.stems()) & used
    for j in range(2):
        d = p.Shard(j)
        assert d.spec() == json.loads((p.ROOT / d.inputs).read_bytes())
        for i in range(24):
            assert d.words(i) == d.words(i ^ 2) == d.words(i ^ 1)
            for words, ends in zip(d.words(i), d.rival(i), strict=True):
                for w, end in zip(words, ends, strict=True):
                    near = w[4 if i % 2 else 1]
                    assert len({near, end, w[d.position(i)]}) == 3
                    if d.indices(i)[1] != 1:
                        assert w[d.position(i ^ 1)] == end


def test_closure_and_injection_partition():
    assert len(set(p.DIRECT)) == 7
    assert len(set(p.PATHS)) == 44
    assert set(p.GROUPS["bank0"]).isdisjoint(p.GROUPS["bank1"])
    assert set(p.GROUPS["bank0"] + p.GROUPS["bank1"]) == set(range(16))
    assert p.SITES["user"] + p.SITES["assistant"] == p.SITES["late"]


def test_target_rank_preserves_ties_and_nonwinners():
    torch = pytest.importorskip("torch")
    from experiments.cale.pivot_neighbor_prefix import scores

    z = torch.tensor([[3.0, 3.0, 1.0, 2.0], [3.0, 2.0, 1.0, 4.0], [4.0, 2.0, 1.0, 3.0]])
    ids = torch.tensor([[0, 1, 2]] * 3)
    y = scores(z, ids)
    assert y[:, 7:].tolist() == [[0, 2], [1, 1], [0, 1]]
    assert y[:, :3].tolist() == z[:, :3].tolist()
    assert y[:, 5:7].tolist() == [[3, 3], [4, 3], [4, 3]]
    z[0, 1] = torch.nan
    with pytest.raises(ValueError, match="logits"):
        scores(z, ids)
