"""Counterexamples for asymmetric decisions, realized dose and masking."""

import itertools

import numpy as np
import pytest

from experiments.cale import pivot_elm as p
from experiments.cale import pivot_elm_data as data
from experiments.cale import pivot_elm_report as r


def test_pair_reversal_is_not_a_transfer_when_tied_or_beaten():
    v = np.array([34, 32, -1, 40, 70, 34, 40])
    q = data.outcome(
        32, 34, np.array([-2, 3, -1, -2, -2, -3, 2]), v, np.arange(7) != 5, v < 50
    )
    assert [
        int(q[k].sum())
        for k in ("T", "flip", "kept", "tie", "listed", "outside", "blocked")
    ] == [1, 4, 1, 1, 2, 1, 3]
    with pytest.raises(ValueError, match="partition"):
        data.outcome(32, 34, np.zeros_like(v), v, np.ones_like(v, bool), v < 50)


def test_geometry_rejects_wrong_direction_or_worker_despite_good_pool():
    gram = np.broadcast_to(np.eye(3) * 24**2, (96, 2, 3, 3)).copy()
    z = np.full((96, 2), 24.0)
    assert data.geometry(gram, z, "24")["valid"]
    z[::3, 0] = -24
    assert not data.geometry(gram, z, "24")["valid"]
    z[::3, 0] = 24
    gram[1::3, 1] *= 1.15
    assert not data.geometry(gram, z, "24")["valid"]


def test_three_way_interaction_matches_six_explicit_orders():
    loss = np.random.default_rng(43).integers(-10, 10, size=(8, 96, 2))
    expect = {name: np.zeros((96, 2)) for name in p.BITS}
    for order in itertools.permutations(p.BITS):
        mask = 0
        for name in order:
            target = mask + p.BITS[name]
            expect[name] += loss[target] - loss[mask]
            mask = target
    result = r.shapley(loss)
    for name, v in expect.items():
        np.testing.assert_array_equal(result[name], v)
    with pytest.raises(ValueError):
        r.shapley(loss[:-1])


def test_control_and_retention_are_both_required():
    a = np.ones((96, 2), bool)
    gap = np.full(a.shape, 2)
    x = {
        "gap": -gap,
        "loss": 2 * gap,
        "retained": a.copy(),
        "T": a,
        "flip": a,
        "kept": ~a,
        "tie": ~a,
        "listed": ~a,
        "outside": ~a,
        "blocked": ~a,
    }
    u = {**x, "loss": 0 * gap, "retained": a.copy()}
    last = {
        "arms": {"24": [x], "24.plus": [u], "24.minus": [u]},
        "native": {"gap": gap},
    }
    first = {"arms": {"24": [u]}, "native": {"correct": a}}

    def passed(valid=True):
        return r.score(last, first, "24", 0, valid)["specific"]

    assert passed() == [True, True] and not any(passed(False))
    u["retained"][:5, 1] = False
    assert passed() == [True, False]
    last["arms"]["24.plus"] = [x]
    assert not any(passed())


def test_bad_cue_cannot_relabel_vocabulary_rows():
    with pytest.raises(ValueError, match="vocabulary pair"):
        data.d.align([], 8, plan=p)
