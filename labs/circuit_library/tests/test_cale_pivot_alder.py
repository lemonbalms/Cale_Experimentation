"""Check power arithmetic, the disjoint matched universe, and the pre-run manifest."""

import itertools
import json
from math import comb

import pytest

from experiments.cale import pivot_alder as p


def test_independent_sets_and_complete_panels():
    old, f, middle = p.history()
    count = set()
    prefixes = set()
    full = set()
    endings = set()
    for i, (a, c) in enumerate(p.pairs()[1]):
        assert a[:5] == c[:5] and {a[-1], c[-1]} == {"A", "C"}
        mid = frozenset(a[1:5])
        assert len(mid) == 4 and mid not in count and mid not in middle
        count.add(mid)
        start = frozenset(a[:-1])
        assert start not in old and start not in prefixes
        prefixes.add(start)
        panel = [a, c]
        if i < 96:
            b, d = p.pairs()[0][i]
            g, h = p.pairs()[2][i]
            assert a[:-1] == b[:-1] == d[:-1]
            assert g[:-1] == h[:-1] == "BD"[i % 2] + a[1:5]
            assert all(x[-1] == y[-1] for x, y in ((g, a), (h, c)))
            assert {b[-1], d[-1]} == {"B", "D"}
            panel.extend([b, d, g, h])
        for w in panel:
            assert len(set(w)) == 6
            assert frozenset(w) not in f and frozenset(w) not in full
            assert frozenset(w[1:]) not in old and frozenset(w[:-1]) not in old
            full.add(frozenset(w))
            endings.add(frozenset(w[1:]))
    assert (len(count), len(full), len(endings)) == (960, 2304, 2112)
    for block, key in enumerate(p.KEYS):
        assert len(p.layout(block)) == 288
        assert p.spec(block) == json.loads(
            (p.ROOT / f"pivot-{key}-inputs.json").read_bytes()
        )
    assert p.pairs()[1] == p.layout(0)[96:192] + list(
        itertools.chain.from_iterable(p.layout(j) for j in (1, 2, 3))
    )


def test_power_bound_counts_empty_blocks_and_minimum_signs():
    assert p.miss(96, 0) == 1 and p.miss(96, 1) == 0
    # With 24 trials only 0..4 failures may occur, so no block of six can be empty.
    for rate in (0.25, 0.88):
        assert p.miss(24, rate) == pytest.approx(
            1
            - sum(comb(24, j) * rate**j * (1 - rate) ** (24 - j) for j in range(20, 25))
        )
    info = p.power()
    assert (
        info["core"]["joint_lower"]["864"] < 0.95 <= info["core"]["joint_lower"]["960"]
    )
    assert info["pulse"]["first_95"] == 2688
    assert len({p.spec(j)["pairs"] for j in range(4)}) == 4
