"""Wording swaps must change one aligned span and never change the list cohort."""

import json
from itertools import product

import pytest

from experiments.cale import pivot_phrasing as p


def test_same_stems_and_opposite_layout_labels_in_all_four_shards():
    fresh = {frozenset(x) for s in p.stems() for pair in p.variants(s) for x in pair}
    assert len(fresh) == 192 * 4
    assert fresh.isdisjoint(
        frozenset(x)
        for s in p.previous.stems()
        for pair in p.previous.pairs.layouts(s)
        for x in pair
    )
    prior = p.previous.previous
    for _ in range(5):
        assert fresh.isdisjoint(
            frozenset(x)
            for s in prior.stems()
            for pair in prior.variants(s)
            for x in pair
        )
        prior = prior.last
    addresses = set()
    for j in range(4):
        part = p.shard(p.ROOT / f"pivot-{694 + j}")
        assert part.spec() == json.loads((p.ROOT / part.inputs).read_bytes())
        for i in range(part.CELLS):
            b, c, w, q = part.indices(i)
            addresses.add((b, c, w, q))
            assert part.words(i) == p.Shard(0).words(b * 24 + c * 8)
            for pair, other in zip(part.words(i), part.rival(i), strict=True):
                for z, word in enumerate(pair):
                    assert word[5 * q] != other[z] == pair[1 - z][5 * q]
    assert addresses == set(product(range(2), range(3), range(16), range(2)))
    with pytest.raises(ValueError):
        p.Shard(4)


def test_reciprocal_wording_contrasts_and_intervention_index():
    assert set(p.MASKS) == set(p.templates.PROBES) and len(set(p.FRAMES)) == 16
    assert p.FRAMES[:2] == p.sites.FRAMES
    for bit in range(7):
        for j in (bit, bit + 7):
            k, a, b = p.EDGES[j]
            assert bit == k and p.MASKS[b] - p.MASKS[a] == 1 << bit
            assert p.MASKS[a] ^ p.MASKS[b] == 1 << bit
    assert p.NAMES[0] == "native" and len(set(p.NAMES)) == len(p.NAMES) == 119
    assert p.TAILS == 135144 and p.FAMILY == 524288
    for site in (*p.REGIONS, "border"):
        assert set(p.SITES["no_" + site]) == set(range(64)) - set(p.SITES[site])
    for v in p.VALUES:
        for q, k in product((0, 1), p.BINARY):
            assert (q, 0, k, v) in p.CORNERS
    assert set(p.CONDITIONS.values()).issubset(p.CORNERS)
