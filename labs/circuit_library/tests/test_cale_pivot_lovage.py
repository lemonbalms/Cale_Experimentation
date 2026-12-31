import json

from experiments.cale import pivot_lovage as p


def test_live_tail_and_all_controls_keep_paired_identity():
    assert p.spec() == json.loads((p.ROOT / "pivot-lovage-inputs.json").read_bytes())
    sets = set()
    for w in p.stems():
        assert len(set(w)) == 6
        cases = p.variants(w)
        assert len({x[1:5] for pair in cases for x in pair}) == 1
        sets.update(frozenset(x) for pair in cases for x in pair)
    assert len(sets) == 768 and p.TAILS == 126720
    assert all(
        frozenset(x) not in sets
        for w in p.old.stems()
        for pair in p.variants(w)
        for x in pair
    )
    assert len(p.SCORES) == 55 and len(p.PAIRS) == 55
    assert p.PAIRS["dNeedraw2"] == ("d1", "d-raw2")
    assert p.PAIRS["pNeedmix3"] == ("p7", "p-mix3")
    assert p.PAIRS["pNeedvalue"] == ("p7", "p6")
    assert p.PAIRS["dOnlygate"] == ("d4", "d0")
    assert p.PAIRS["dNeedBrow"] == ("d7", "d-Brow")
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1)
        for pair, rival in zip(p.words(i), p.rival(i), strict=True):
            for z, x in enumerate(pair):
                assert rival[z] != x[p.position(i)]
                if i // 4 % 3 == 1:
                    assert x[0] == x[-1]
                if i // 4 % 3 == 2:
                    assert "B" not in x
