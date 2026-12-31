import json

import pytest

from experiments.cale import pivot_tributary as p


def test_disjoint_discovery_and_replication_without_cue_drift():
    assert json.loads((p.ROOT / "pivot-tributary-inputs.json").read_bytes()) == p.spec()
    assert len(p.stems()) == 288

    def sets(stems):
        return {frozenset(x) for w in stems for pair in p.variants(w) for x in pair}

    a, b, c = [sets(p.stems()[i : i + 96]) for i in (0, 96, 192)]
    assert len(a | b | c) == 1152 and (a | b | c).isdisjoint(sets(p.old.stems()))
    for i in range(52):
        assert len(p.words(i)) == 96 and p.words(i) == p.words(i ^ 1)
        for pair, labels in zip(p.words(i), p.rival(i), strict=True):
            for w, l in zip(pair, labels, strict=True):
                assert w[p.position(i)] != l
                if p.indices(i)[1] != 1:
                    assert l == w[p.position(i ^ 1)]
    assert [p.indices(i)[2] for i in range(48, 52)] == [0, 0, 3, 3]
    with pytest.raises(ValueError):
        p.words(52)


def test_predeclared_arms_and_tests():
    assert p.HOLDOUT == 48 and len(p.NAMES) == len(set(p.NAMES)) == 38
    assert p.TAILS == 9216 and p.TAILS < p.FAMILY
    assert p.BASES == {"put": "native", "omit": "whole", "block": "native"}
    assert p.NAMES[0] == "native"
