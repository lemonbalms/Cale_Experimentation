"""Keep discovery, controls and test measurements disjoint."""

import numpy as np
import pytest

from experiments.cale.pivot_fennel_select import check_sets, choose, verify_ratios


def test_paired_rank_uses_signed_means_and_breaks_ties_by_id():
    a = np.zeros((2, 96, 512))
    a[1, :, 489] = 2
    a[0, :, 3] = 2
    a[:, :, 1] = -10
    selected = choose(a, np.ones(512))
    assert selected["rank"][:3] == [3, 489, 0] and selected["rank"][-1] == 1
    left, mid, right = selected["groups"]
    assert len(set(left + mid + right)) == 96
    assert mid[0] < right[0] < mid[1]
    assert selected["ratios"]["32"] == [1, 1]


def test_both_peers_follow_nearest_remaining_norm():
    w = np.ones(512)
    w[[0, 51, 82]] = [9, 8, 9.1]
    s = choose(np.zeros((2, 96, 512)), w)
    assert [g[0] for g in s["groups"]] == [0, 82, 51]
    assert s["ratios"]["1"][1] < 0.95


def test_new_items_cannot_be_appended_to_ranking():
    with pytest.raises(ValueError):
        choose(np.ones((2, 192, 512)), np.ones(512))
    with pytest.raises(ValueError):
        choose(np.ones((2, 96, 512)), np.zeros(512))


def test_blas_roundoff_never_changes_control_eligibility():
    verify_ratios({"4": [1.0, 1.0]}, {"4": [np.nextafter(1.0, 0), 1.0]})
    for a, b in [
        (1.0, 1.00001),
        (0.95, np.nextafter(0.95, 0)),
        (1.05, np.nextafter(1.05, 2)),
    ]:
        with pytest.raises(ValueError):
            verify_ratios({"4": [a, 1.0]}, {"4": [b, 1.0]})


def test_raw_tie_priority_and_rejection_at_the_top_cut():
    z = np.zeros((2, 96, 512))
    z[0, 0, :2] = [0.5, 0.375]
    z[1, 0, :2] = [0.5625, 0.6875]
    w = np.ones(512)
    rank = choose(z, w)
    assert rank["rank"][:2] == [0, 1]
    other = choose(z, w)
    other["groups"][0][:2] = [1, 0]
    with pytest.raises(ValueError, match="membership"):
        check_sets(rank, other)
