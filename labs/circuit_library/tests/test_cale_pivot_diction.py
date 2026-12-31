"""A wording pair changes position 18 only, with matched opposite cues."""

import json
from itertools import product

import pytest

from experiments.cale import pivot_diction as p


def test_disjoint_stems_and_sealed_endpoints():
    fresh = {
        frozenset(w) for s in p.stems() for pair in p.prev.variants(s) for w in pair
    }
    assert len(fresh) == 192 * 4
    assert fresh.isdisjoint(
        frozenset(w)
        for s in p.prev.stems()
        for pair in p.prev.variants(s)
        for w in pair
    )
    before = p.prev.previous
    assert fresh.isdisjoint(
        frozenset(w)
        for s in before.stems()
        for pair in before.pairs.layouts(s)
        for w in pair
    )
    for j in (0, 1):
        part = p.shard(p.ROOT / f"pivot-{698 + j}")
        assert part.spec() == json.loads((p.ROOT / part.inputs).read_bytes())
        assert p.FRAMES[2 * j].replace(" list ", " sequence ") == p.FRAMES[2 * j + 1]
        assert [part.indices(i) for i in range(24)] == list(
            product(range(2), range(3), range(2), range(2))
        )
        for i in range(24):
            assert part.words(i) == part.words(i ^ 2)
            for pair, rivals in zip(part.words(i), part.rival(i), strict=True):
                for z, rival in enumerate(rivals):
                    assert (
                        pair[1 - z][p.Shard.position(i)]
                        == rival
                        != pair[z][part.position(i)]
                    )
    with pytest.raises(ValueError):
        p.Shard(2)


def test_full_factorial_and_complementary_patches():
    assert len(set(p.NAMES)) == len(p.NAMES) == 285
    assert p.NAMES[0] == "native" and len(p.KEYS) == len(set(p.KEYS)) == 183
    assert p.TAILS == 263520
    for m in p.MASKS:
        assert p.complement(m) != m and p.complement(p.complement(m)) == m
    assert p.FULL == p.complement("home") == "QGKV"
    for j, m in enumerate(p.CUBE):
        assert j == sum(1 << i for i, k in enumerate(p.FACTORS) if k in m)
    with pytest.raises(ValueError):
        p.complement("partial")
