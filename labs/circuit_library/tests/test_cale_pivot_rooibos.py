import json

from experiments.cale import pivot_rooibos as p


def test_joint_and_operands_use_all_cells_and_unseen_stems():
    assert p.spec() == json.loads((p.ROOT / "pivot-rooibos-inputs.json").read_bytes())
    assert p.TAILS == 359424 <= p.FAMILY
    assert len(p.SCORES) == 67
    assert len(set(p.SCORES)) == 67 and len(p.stems()) == 384
    prior = {
        frozenset(x) for w in p.old.stems() for pair in p.variants(w) for x in pair
    }
    current = {frozenset(x) for w in p.stems() for pair in p.variants(w) for x in pair}
    assert len(current) == 1536 and prior.isdisjoint(current)
    for i in range(48):
        assert p.words(i) == p.words(i ^ 1)
        assert len(p.words(i)) == 96
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for x, r in zip(pair, rivals, strict=True):
                assert x[p.position(i)] != r
                if i // 4 % 3 == 2:
                    assert "B" not in x and x[0] != x[-1]
    assert p.PAIRS["dropcarry"] == ("p7", "u60")
    assert p.PAIRS["dropinput"] == ("u31", "u30")
    assert p.PAIRS["puth22"] == ("u33", "p0")
    assert p.PAIRS["droph22Need14"] == ("u31", "droph2223")
    assert p.WEIGHT_TESTS["cuth22"] == "u31"
    assert p.WEIGHT_TESTS["soloh22"] == "u33"
    assert len(p.PAIRS) == 71 and len(p.WEIGHT_TESTS) == 8
    assert p.PANELS == ((1, 2), (3, 4)) and len(p.MASKS) == 20
