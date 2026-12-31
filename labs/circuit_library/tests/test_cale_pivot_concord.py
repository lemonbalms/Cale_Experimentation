"""Guard the sealed list identities and paired concord interventions."""

import json

from experiments.cale import pivot_concord as p


def test_lists_are_fresh_with_two_reciprocal_queries():
    assert p.spec() == json.loads((p.ROOT / "pivot-concord-inputs.json").read_bytes())

    def sets(design):
        return {
            frozenset(w)
            for s in design.stems()
            for pair in design.variants(s)
            for w in pair
        }

    assert len(sets(p)) == 4 * 192 and sets(p).isdisjoint(
        sets(p.last) | sets(p.last.last) | sets(p.last.last.last)
    )
    for i in range(p.CELLS):
        assert p.words(i) == p.words(i ^ 1)
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for w, r in zip(pair, rivals, strict=True):
                assert w[p.position(i)] != r


def test_interventions_cross_both_pathways_without_mixing_edit_and_replay():
    assert p.HEADS == (7, 6)
    assert len(p.NAMES) == len(set(p.NAMES)) == 352
    assert p.NAMES[:112] == p.prior.NAMES
    assert p.NAMES[0] == "native"
    assert set(p.JOINT["bothOff"][0]) == set(p.JOINT["bothOff"][1]) == {6, 7}
    assert set(p.SINGLE).isdisjoint(p.JOINT)
    for k in p.MATCHES:
        assert k not in p.MATCHES[k]
    assert p.TAILS <= p.FAMILY
    assert len(set(p.CONTRASTS)) == len(p.CONTRASTS)
