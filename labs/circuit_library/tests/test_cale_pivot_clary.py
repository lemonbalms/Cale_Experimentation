import json

from experiments.cale import pivot_clary as p


def test_live_tail_and_all_controls_keep_paired_identity():
    assert p.spec() == json.loads((p.ROOT / "pivot-clary-inputs.json").read_bytes())
    sets = set()
    for w in p.stems():
        assert len(set(w)) == 6
        cases = p.variants(w)
        assert len({x[1:5] for pair in cases for x in pair}) == 1
        sets.update(frozenset(x) for pair in cases for x in pair)
    assert len(sets) == 768 and p.TAILS == 116928
    assert all(
        frozenset(x) not in sets
        for w in p.old.stems()
        for pair in p.variants(w)
        for x in pair
    )
    assert {name for pair in p.PAIRS.values() for name in pair} <= {"0000", *p.SCORES}
    assert len(p.SCORES) == 25 and len(p.PAIRS) == 29
    assert p.PAIRS["stopT"] == ("1111", "NT")
    assert p.PAIRS["missingA"] == ("0111", "PM")
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1)
        for pair, rival in zip(p.words(i), p.rival(i), strict=True):
            for z, x in enumerate(pair):
                assert rival[z] != x[p.position(i)]
                if i // 4 % 3 == 1:
                    assert x[0] == x[-1]
                if i // 4 % 3 == 2:
                    assert "B" not in x
