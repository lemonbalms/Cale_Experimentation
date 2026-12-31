"""Check the independent endpoint-preserving and novel donor addresses."""

import json

from experiments.cale import pivot_graft as p


def test_new_lists_have_two_distinct_middles_and_disjoint_novel_endpoints():
    assert p.spec() == json.loads((p.ROOT / "pivot-graft-inputs.json").read_bytes())
    sets = {
        frozenset(w) for s in p.stems() for pair in p.pairs.layouts(s) for w in pair
    }
    assert len(sets) == 192 * 9
    prev = p.previous
    for _ in range(5):
        assert sets.isdisjoint(
            frozenset(w)
            for s in prev.stems()
            for pair in p.pairs.variants(s)
            for w in pair
        )
        prev = prev.last
    for i in range(p.HOLDOUT):
        b, c, f, q = p.indices(i)
        j, k = p.donor(i), p.donor(i, True)
        assert p.indices(j) == (b, 3 + c, f, q)
        assert p.indices(k) == (b, 6, f, q)
        assert p.words(j) == p.words(j ^ 1) == p.words(j ^ 2)
        for pair, alt, other in zip(p.words(i), p.words(j), p.words(k), strict=True):
            for x, y, z in zip(pair, alt, other, strict=True):
                assert x[::5] == y[::5]
                assert y[1:5] == z[1:5]
                assert set(x).isdisjoint(z)
                assert set(x[1:5]).isdisjoint(y)
                if c != 1:
                    assert alt[0][::5] == alt[1][::5][::-1]


def test_arms_and_prior_token_layout_are_bound():
    assert len(p.NAMES) == len(set(p.NAMES)) == 43
    assert len(p.TESTS) == len(set(p.TESTS)) == 44
    assert p.TAILS == 8448
    for i in range(p.CELLS):
        assert len(p.row_names(i)) == (43 if i < 24 else 1)
        assert p.words(i) == p.words(i ^ 1)
        for row, rival in zip(p.words(i), p.rival(i), strict=True):
            for w, r in zip(row, rival, strict=True):
                assert w[p.position(i)] != r
