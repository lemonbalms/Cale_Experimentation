"""Guard the sealed list identities and nested, matched token interventions."""

import json

from experiments.cale import pivot_littoral as p


def test_lists_are_fresh_with_two_reciprocal_queries():
    assert p.spec() == json.loads((p.ROOT / "pivot-littoral-inputs.json").read_bytes())

    def sets(design):
        return {
            frozenset(w)
            for s in design.stems()
            for pair in design.variants(s)
            for w in pair
        }

    assert len(sets(p)) == 4 * 192 and sets(p).isdisjoint(sets(p.last))
    for i in range(p.CELLS):
        assert p.words(i) == p.words(i ^ 1)
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for w, r in zip(pair, rivals, strict=True):
                assert w[p.position(i)] != r


def test_nested_partitions_cover_exactly_the_candidates():
    s = p.SITES
    assert sum((s[k] for k in p.GROUPS), ()) == s["active"] == p.last.SITES["rest"][23:]
    assert [len(s[k]) for k in p.GROUPS] == [16, 10, 8]
    assert s["sep"] == (41, 42, 44, 45, 47, 48, 50, 51, 53, 54)
    assert sum((s[k] for k in (*p.MATCHED, "tail")), ()) == s["border"]
    assert s["prev"] + s["last"] == s["tail"] == (62, 63)
    assert all(len(s[k]) == 2 for k in p.MATCHED)
    assert set(p.REFERENCES["tail"]) == set(p.MATCHED)
    assert p.PARENTS["last"] == "tail"


def test_interventions_include_each_complement_and_both_native_gates():
    for s in p.REGIONS:
        assert sorted(p.SITES[s] + p.SITES["no_" + s]) == list(range(64))
        for site in (s, "no_" + s):
            for pair in (
                (site, "none"),
                ("none", site),
                (site, site),
                (site, "all"),
                ("all", site),
            ):
                for q in (0, 1):
                    assert (q, 0, *pair) in p.CORNERS
    assert all(
        (q, g, k, v) in p.CORNERS
        for q in (0, 1)
        for g in (0, 1)
        for k in p.BINARY
        for v in p.BINARY
    )
    assert len(set(p.CORNERS)) == len(p.CORNERS) == 228
    assert len(p.NAMES) == 455
    assert len(set(p.COMPARE)) == len(p.COMPARE) == 192
    assert p.TAILS == 147456 <= p.FAMILY
