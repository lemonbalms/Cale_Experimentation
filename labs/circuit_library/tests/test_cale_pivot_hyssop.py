import json

from experiments.cale import pivot_hyssop as p


def test_joint_and_operands_use_all_cells_and_unseen_stems():
    assert p.spec() == json.loads((p.ROOT / "pivot-hyssop-inputs.json").read_bytes())
    assert p.TAILS == 103680 <= p.FAMILY
    assert len(p.SCORES) == 37
    assert len(set(p.SCORES)) == 37 and len(p.stems()) == 192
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
    assert p.PAIRS["dNeed14"] == ("d7", "dm6")
    assert p.PAIRS["dOnly23"] == ("dm6", "d0")
    assert p.PAIRS["putattention"] == ("u6", "p0")
    assert p.PAIRS["dropcontent"] == ("p7", "u5")
    assert p.COMBOS["pLow14"] == ["pm9", "pm1", "pm8", "p0"]
    assert p.COMBOS["dHigh14"] == ["d7", "dm7", "dm14", "dm6"]
    descriptive = {p.state(m, i) for m in "pd" for i in (3, 5, 10, 12)}
    assert (set(p.SCORES) | {"p0"}) - descriptive == {
        k for paths in [p.PAIRS, p.COMBOS] for v in paths.values() for k in v
    }
