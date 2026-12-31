"""Check paired order, list exclusions, cue direction and control budget before scoring."""

import json

import pytest

from experiments.cale import pivot_estuary as p


def test_lists_and_conditions_do_not_reuse_the_discovery_set():
    assert p.spec() == json.loads((p.ROOT / "pivot-estuary-inputs.json").read_bytes())
    seen = {frozenset(x) for w in p.old.stems() for pair in p.variants(w) for x in pair}
    assert len(p.stems()) == 192
    for stem in p.stems():
        groups = {frozenset(x) for pair in p.layouts(stem) for x in pair}
        assert len(groups) == 9 and groups.isdisjoint(seen)
        seen.update(groups)
    for i in range(56):
        assert p.words(i) == p.words(i ^ 1)
        for row, rival in zip(p.words(i), p.rival(i), strict=True):
            for x, y in zip(row, rival, strict=True):
                assert x[p.position(i)] != y


def test_new_middle_letters_and_matched_donor_placements():
    for i in range(24):
        a, b = p.donor(i), p.donor(i, True)
        block, c, w, q = p.indices(i)
        assert p.indices(a) == (block, c + 3, w, q)
        assert p.indices(b) == (block, 6, w, q)
        for r, s, u in zip(p.words(i), p.words(a), p.words(b), strict=True):
            for z, word in enumerate(r):
                assert set(word).isdisjoint(u[z])
                assert set(word).isdisjoint(s[z][1:5])
                assert s[z][1:5] == u[z][1:5]
                assert word[::5] == s[z][::5]
                if c != 1:
                    assert word[::5] == s[1 - z][::-5]
    assert p.HEADS == (7, 6)
    assert p.TAILS == 9984 and p.TAILS < p.FAMILY
    assert len(p.NAMES) == len(set(p.NAMES)) == 48
    with pytest.raises(ValueError, match="recipient"):
        p.donor(26)
    with pytest.raises(ValueError, match="twelve"):
        p.layouts("E" * 12)
