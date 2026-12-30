"""Ensure the expert search never consumes the held-out panels."""

import json

from experiments.cale import pivot_palm as p


def test_history_and_confirmatory_prompts_are_disjoint():
    assert p.spec() == json.loads((p.ROOT / "pivot-palm-inputs.json").read_bytes())
    assert p.pairs()[:96] == p.old.pairs()[:96]
    five, six, mid = map(set, p.old.capacity.p.history())
    for idx, (a, b) in enumerate(p.old.old.pairs() + p.old.pairs() + p.pairs()[96:]):
        if idx >= 576:
            assert a[:5] == b[:5] and {a[5], b[5]} == set("AC")
            assert frozenset(a[1:5]) not in mid
            assert all(
                frozenset(w) not in six
                and frozenset(w[:5]) not in five
                and frozenset(w[1:]) not in five
                for w in (a, b)
            )
        for w in (a, b):
            five.update((frozenset(w[:5]), frozenset(w[1:])))
            six.add(frozenset(w))
            mid.add(frozenset(w[1:5]))
    assert len(p.pairs()) == 288


def test_selection_sign_order_and_held_out_family():
    assert p.select([-1, 0, 2, 2, 4, 3] + [0] * 250) == [4, 5, 2, 3, 1, 6, 7, 8]
    assert len(set(p.PATHS.values())) == 15
    n = (
        16
        * 2
        * len(p.METRICS)
        * 2
        * 3
        * (2 * (len(p.PATHS) + 2 * len(p.BANKS)) + len(p.BANKS))
    )
    assert n == 31680 <= p.FAMILY and p.old.capacity.minimum(p.FAMILY) == 21
