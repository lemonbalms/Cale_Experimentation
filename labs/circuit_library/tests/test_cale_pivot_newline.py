"""Guard the sealed list identities and paired newline interventions."""

import json

from experiments.cale import pivot_newline as p


def test_lists_are_fresh_with_two_reciprocal_queries():
    assert p.spec() == json.loads((p.ROOT / "pivot-newline-inputs.json").read_bytes())

    def sets(design):
        return {
            frozenset(w)
            for s in design.stems()
            for pair in design.variants(s)
            for w in pair
        }

    assert len(sets(p)) == 4 * 192 and sets(p).isdisjoint(
        sets(p.last) | sets(p.last.last)
    )
    for i in range(p.CELLS):
        assert p.words(i) == p.words(i ^ 1)
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for w, r in zip(pair, rivals, strict=True):
                assert w[p.position(i)] != r


def test_pairs_and_singles_distinguish_identity_and_location():
    s = p.SITES
    assert s["late"] == s["user"] + s["assistant"] == (58, 61)
    assert s["early"] == (34, 38) and s["markers"] == (59, 60)
    assert p.REFERENCES["late"] == ("early", "markers")
    assert s["border"] == tuple(range(56, 64))
    assert s["active"] == p.last.SITES["active"]
    assert len(set(s["early"] + s["markers"] + s["late"])) == 6
    assert all((u, v) in p.PAIRS for u in p.GROUPS for v in p.GROUPS)
    assert p.LABELS == ("list/state", "sequence/print")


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
    assert len(set(p.CORNERS)) == len(p.CORNERS) == 160
    assert len(p.NAMES) == 319
    assert len(set(p.COMPARE)) == len(p.COMPARE) == 150
    assert p.TAILS == 115200 and p.PAIR_TAILS == 960
    assert p.TAILS + p.PAIR_TAILS <= p.FAMILY
