import json

from experiments.cale import pivot_cacao as p


def test_precision_comparison_uses_two_unseen_blocks_and_identical_lists():
    assert p.spec() == json.loads((p.ROOT / "pivot-cacao-inputs.json").read_bytes())
    assert p.TAILS == 240 and p.FAMILY == 524288
    assert len(p.stems()) == 192
    seen = {frozenset(x) for w in p.old.stems() for pair in p.variants(w) for x in pair}
    fresh = {frozenset(x) for w in p.stems() for pair in p.variants(w) for x in pair}
    assert len(fresh) == 4 * 192 and seen.isdisjoint(fresh)
    for i in (0, 2):
        assert p.words(i) == p.words(i + 1)
        assert p.position(i) == 0 and p.position(i + 1) == 5
        for a, b in p.words(i):
            assert a[0] == b[-1] == "B" and a[-1] == b[0] != "B"
