"""Check the frozen cohorts, token partition and both directions of every edit."""

import json

from experiments.cale import pivot_strait as p


def test_reserved_stems_and_opposite_labels():
    assert p.spec() == json.loads((p.ROOT / "pivot-strait-inputs.json").read_bytes())
    old = {frozenset(w) for s in p.last.stems() for t in p.variants(s) for w in t}
    old.update(
        frozenset(w)
        for s in p.last.last.stems()
        for t in p.last.last.layouts(s)
        for w in t
    )
    sets = {frozenset(w) for s in p.stems() for t in p.variants(s) for w in t}
    assert len(sets) == 192 * 4 and sets.isdisjoint(old)
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1)
        for pair, rival in zip(p.words(i), p.rival(i), strict=True):
            for w, r in zip(pair, rival, strict=True):
                assert w[p.position(i)] != r


def test_all_site_interventions_and_restorations():
    assert sorted(i for s in p.GROUPS for i in p.SITES[s]) == list(range(64))
    assert p.SITES["cue"] == (23,)
    assert p.SITES["ends"] == (40, 55)
    assert p.SITES["middle"] == (43, 46, 49, 52)
    assert p.SITES["inner"] == (43, 52) and p.SITES["next"] == (41, 56)
    for s in p.REGIONS:
        assert sorted(p.SITES[s] + p.SITES["no_" + s]) == list(range(64))
        for k in (s, "no_" + s):
            for x in p.BINARY:
                for q in (0, 1):
                    assert (q, 0, k, x) in p.CORNERS and (q, 0, x, k) in p.CORNERS
    assert all(
        (q, 0, s, t) in p.CORNERS for q in (0, 1) for s in p.GROUPS for t in p.GROUPS
    )
    assert len(set(p.CORNERS)) == len(p.CORNERS) == 152
    assert len(set(p.NAMES)) == len(p.NAMES) == 303
    assert len(set(p.COMPARE)) == 52 and p.TAILS == 39936
