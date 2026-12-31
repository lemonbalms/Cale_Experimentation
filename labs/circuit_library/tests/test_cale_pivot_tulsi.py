import json

from experiments.cale import pivot_tulsi as p


def test_joint_and_operands_use_all_cells_and_unseen_stems():
    assert p.spec() == json.loads((p.ROOT / "pivot-tulsi-inputs.json").read_bytes())
    assert p.TAILS == 119808 <= p.FAMILY
    assert len(p.SCORES) == 43
    assert len(set(p.SCORES)) == 43 and len(p.stems()) == 192
    prior = {
        frozenset(x) for w in p.old.stems() for pair in p.variants(w) for x in pair
    }
    current = {frozenset(x) for w in p.stems() for pair in p.variants(w) for x in pair}
    assert len(current) == 768 and prior.isdisjoint(current)
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1)
        assert len(p.words(i)) == 96
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for x, r in zip(pair, rivals, strict=True):
                assert x[p.position(i)] != r
                if i // 4 % 3 == 2:
                    assert "B" not in x and x[0] != x[-1]
    assert p.PAIRS["dNeed14"] == ("d7", "d23")
    assert p.PAIRS["dropinput"] == ("p7", "u30")
    assert p.PAIRS["putroutedNeed14"] == ("u4", "putrouted23")
    assert p.PAIRS["dropmlpOnly14"] == ("dropmlp14", "u3")
    assert set(p.MASKS) == {1, 2, 4, 8, 16, 28, 30, 29, 27, 23, 15, 3}
    assert len(p.PAIRS) == 47 and len(p.WEIGHT_TESTS) == 6
    assert set(p.SCORES) | {"p0"} == {v for group in p.PAIRS.values() for v in group}
