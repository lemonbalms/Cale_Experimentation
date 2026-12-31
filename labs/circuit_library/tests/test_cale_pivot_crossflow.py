import json

import pytest

from experiments.cale import pivot_crossflow as p


def test_fresh_cohorts_retain_paired_labels_and_cues():
    assert p.spec() == json.loads((p.ROOT / "pivot-crossflow-inputs.json").read_bytes())
    assert len(p.stems()) == 192 and p.CELLS == 48

    def signatures(study):
        return {
            frozenset(x) for w in study.stems() for pair in p.variants(w) for x in pair
        }

    fresh = signatures(p)
    assert len(fresh) == 768 and fresh.isdisjoint(signatures(p.old))
    for i in range(48):
        assert p.words(i) == p.words(i ^ 1) == p.words(i ^ 2) == p.words(i ^ 4)
        for pair, rivals in zip(p.words(i), p.rival(i), strict=True):
            for w, c in zip(pair, rivals, strict=True):
                assert w[p.position(i)] != c
                if p.indices(i)[1] != 1:
                    assert w[p.position(i ^ 1)] == c
    with pytest.raises(ValueError):
        p.words(48)


def test_verb_cross_and_interventions_are_frozen():
    assert p.FRAMES[::3] == p.caraway.TEMPLATES
    for k in (0, 2):
        assert p.FRAMES[k].replace("state", "print") == p.FRAMES[k + 1]
    assert len(p.NAMES) == len(set(p.NAMES)) == 26 and p.TAILS == 11520
    assert p.TAILS <= p.FAMILY
