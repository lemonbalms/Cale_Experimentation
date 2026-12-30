import json

from experiments.cale import pivot_cress as p


def test_blind_cross_and_all_controls_keep_paired_identity():
    assert p.spec() == json.loads((p.ROOT / "pivot-cress-inputs.json").read_bytes())
    sets = set()
    for w in p.stems():
        assert len(set(w)) == 6
        cases = p.variants(w)
        assert len({x[1:5] for pair in cases for x in pair}) == 1
        sets.update(frozenset(x) for pair in cases for x in pair)
    assert len(sets) == 768 and p.TAILS == 6924
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1)
        for j in range(3):
            src = p.donors(i, j)
            assert len(src) == 64 and 0 <= min(src) <= max(src) < 384
        for pair, rival in zip(p.words(i), p.rival(i), strict=True):
            for z, x in enumerate(pair):
                assert rival[z] != x[p.position(i)]
                if i // 4 % 3 == 1:
                    assert x[0] == x[-1]
                if i // 4 % 3 == 2:
                    assert "B" not in x
