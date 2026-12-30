"""The narrowing step spends no fresh replication stems."""

import json

from experiments.cale import pivot_pine as p


def test_pine_pairs_and_plan_digest_are_frozen():
    manifest = json.loads((p.ROOT / "pivot-pine-inputs.json").read_bytes())
    assert p.spec() == manifest and p.spec()["pairs"] == p.old.spec()["pairs"]
    assert len(p.pairs()) == 288
    assert len({a[:5] for a, b in p.pairs()}) == 288
    assert all(a[:-1] == b[:-1] and {a[5], b[5]} == set("AC") for a, b in p.pairs())


def test_signed_controls_fit_the_family_without_pooling_lists_or_cues():
    assert len(p.PANELS) == 3 and len(p.FRAMES) == 8
    assert p.TARGETS == (("pulse", "C"), ("natural", "C"), ("natural", "A"))
    arms = sum(len(p.variants(k)) for k, _ in p.TARGETS)
    assert p.variants("pulse")[:-1] == p.variants("natural")
    assert len(p.SUBSETS) == 7 and len(set(p.SUBSETS)) == 7
    n = 24 * arms * len(p.CONTEXTS) * len(p.BRANCHES) * 2 * 2 * 5
    assert n == 63360 and n <= p.FAMILY
