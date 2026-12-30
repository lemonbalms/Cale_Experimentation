import json

from experiments.cale import pivot_caraway as p


def test_matched_presence_and_cue_conditions():
    assert p.spec() == json.loads((p.ROOT / "pivot-caraway-inputs.json").read_bytes())
    seen = set()
    for i in range(0, 24, 6):
        assert len(p.words(i)) == 48
        for group in p.words(i):
            a, b, c, n = group
            assert len(set(n)) == 6 and set(n).isdisjoint("ABCD")
            assert a == "B" + n[1:] and set(a) == set(b) == set(c)
            assert all(x[p.position(i + j)] == "B" for j, x in enumerate(group[:3]))
            for w in (a, n):
                assert frozenset(w) not in seen
                seen.add(frozenset(w))
        assert all(p.words(i + k) == p.words(i) for k in range(1, 6))
    assert len(seen) == 384 and p.TAILS == 16128
