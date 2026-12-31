"""No shared answers or discovery items across the factorial and previous experiments."""

import json

import pytest

from experiments.cale import pivot_fjord as p


def test_disjoint_lists_and_locked_design():
    assert p.spec() == json.loads((p.ROOT / "pivot-fjord-inputs.json").read_bytes())
    prior = {
        frozenset(w) for s in p.last.stems() for pair in p.last.layouts(s) for w in pair
    }
    new = {frozenset(w) for s in p.stems() for pair in p.variants(s) for w in pair}
    assert len(new) == 192 * 4 and prior.isdisjoint(new)
    for i in range(24):
        assert p.words(i) == p.words(i ^ 1)
        for pair, rival in zip(p.words(i), p.rival(i), strict=True):
            for x, y in zip(pair, rival, strict=True):
                assert x[p.position(i)] != y
    with pytest.raises(ValueError, match="row"):
        p.indices(24)


def test_precommitted_corners_and_contrasts():
    assert len(p.NAMES) == len(set(p.NAMES)) == 90
    assert p.TAILS == 8448
    for h in p.HEADS:
        for t in p.ACTIONS:
            assert set(p.contrast(h, t)) <= set(p.NAMES)
        for k, i in p.BITS.items():
            assert p.contrast(h, "put" + k) == ("native", p.arm(h, i))
            assert p.contrast(h, "omit" + k) == (p.arm(h, 15 - i), p.arm(h, 15))
