import json

import pytest

from experiments.cale import pivot_chicory as p


def test_cohorts_match_labels_but_never_reuse_letter_sets():
    assert p.spec() == json.loads((p.ROOT / "pivot-chicory-inputs.json").read_bytes())
    assert len(p.stems()) == 192 and p.CELLS == 24 and p.TAILS == 10752 <= p.FAMILY
    fresh = {frozenset(x) for w in p.stems() for pair in p.variants(w) for x in pair}
    prior = {
        frozenset(x)
        for study in (p.old, p.old.old)
        for w in study.stems()
        for pair in p.variants(w)
        for x in pair
    }
    assert len(fresh) == 768 and not fresh & prior
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1) == p.words(i ^ 2)
        assert len(p.words(i)) == 96
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for w, r in zip(pair, rivals, strict=True):
                assert w[p.position(i)] != r
                if i // 4 % 3 != 1:
                    assert w[p.position(i ^ 1)] == r
    with pytest.raises(ValueError, match="row"):
        p.words(24)


def test_head_controls_and_factors_are_fixed():
    assert p.HEADS == (21, 22, 23) and p.PAIR["restore"] == ("swap", "hold22")
    assert p.TESTS["induce"] == ("put21", "put23", "putR", "putL")
    assert len(p.NAMES) == len(set(p.NAMES)) == 23
    assert set(p.NAMES) == {
        v for d in (p.PAIR, p.TESTS) for pair in d.values() for v in pair
    }
