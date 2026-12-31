"""Reversal coincidence requires common examples, a strict sign and paired controls."""

import numpy as np
import pytest

from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_chain as chain


def grid(site, shift):
    # Only half the items reverse. Zero on the other half is a tie.
    on = np.roll(np.arange(96) < 48, shift)
    return np.array(
        [
            -q * (site in p.SITES[v]) * (2 * (site in p.SITES[k]) - 1) * on
            for q, g, k, v in p.CORNERS
        ],
        dtype=float,
    )


def test_equal_marginals_are_not_a_shared_path():
    scores = {s: grid(63, 0) for s in p.STAGES}
    scores["live"] = grid(63, 48)
    d = chain.paired(scores)
    assert all(d[s] == 48 for s in p.STAGES)
    assert d["throughGate"] == d["liveOnly"] == d["fixedOnly"] == 48
    assert d["throughFinal"] == d["rest.path"] == d["rest.exclusive"] == 0
    scores["live"][0, 0] = np.nan
    with pytest.raises(ValueError, match="grid"):
        chain.paired(scores)


def test_restricted_site_needs_a_and_b_and_no_complement_flip():
    scores = {s: grid(63, 0) for s in p.STAGES}
    scores["post"] = grid(63, 8)
    scores["fixed"] = grid(63, 16)
    d = chain.paired(scores)
    assert d["throughFinal"] == d["throughBothGates"] == 40
    assert d["throughBothMLPs"] == 32
    assert d["rest.path"] == d["rest.exclusive"] == 40
    assert d["ends"] == 0
    scores["live"] += grid(55, 0)
    d = chain.paired(scores)
    assert d["ends.path"] == d["rest.path"] == 40
    assert d["ends.exclusive"] == d["rest.exclusive"] == 0
