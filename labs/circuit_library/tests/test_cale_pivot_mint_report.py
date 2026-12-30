"""Small examples with known ordering, effects, exact tests and geometry gates."""

import numpy as np
import pytest

from experiments.cale import pivot_mint_report as r


def test_all_tokens_and_each_worker_must_match():
    good = np.stack([np.eye(3)] * 12)
    assert r.data.geometry(good)["matched"]
    good[0, 0, 1] = good[0, 1, 0] = 0.1
    assert not r.data.geometry(good)["matched"]
    good[0] = np.eye(3)
    good[11, 1, 1] = 1.2
    assert not r.data.geometry(good)["matched"]
    good[0, 0, 1] = 2
    with pytest.raises(ValueError):
        r.data.geometry(good)


def test_both_correct_counts_do_not_confuse_cancelling_flips():
    v = {
        name: {
            c + "." + rte + "." + metric: np.array([1, 0, 1])
            for c in "AC"
            for rte in r.p.ROUTES
            for metric in ("strict", "peer")
        }
        for name in r.p.MODES
    }
    v["h5"]["C.live.strict"] = np.array([0, 1, 1])
    y = r.paired_counts(v, "AC")
    assert y["ref"]["live.strict"]["pairs"] == 2
    assert y["h5"]["live.strict"] == {"pairs": 1, "lost": 1, "gained": 1}


def test_order_reconstructs_the_same_pair_before_scoring():
    blocks = [
        np.repeat(np.arange(j, 96, 3)[:, None] * 10, 2, axis=1) + [0, 1]
        for j in range(3)
    ]
    seq = [("CA", "CC") if i % 2 else ("CC", "CA") for i in range(96)]
    a = r.order([x.reshape(64, 1) for x in blocks], seq)
    assert np.array_equal(a[:, 0, 0], np.arange(96) * 10 + 1 - np.arange(96) % 2)


def test_gap_targets_the_ending_even_on_first_cue():
    rows = np.array([[5, 2, 3, 1, 7, 43, 32, 7, 5], [7, 2, 3, 1, 7, 32, 43, 7, 7]])
    y = r.measures(rows, "C", np.array([43, 43]))
    assert y.tolist() == [[1, 2, 0, -2, 3, 5], [0, 0, 0, -4, 3, 7]]


def test_rescue_compares_against_head_zero_not_native():
    values = {k: {"signal.T": np.ones(96) * i} for i, k in enumerate(r.p.MODES)}
    z = r.effect(values)
    ix = r.p.MODES.index
    assert z["keep.signal.T"][0].tolist() == [
        ix("keep" + v) - ix("h5") for v in ("", ".plus", ".minus")
    ]
    for name, ref in (
        ("near", ("h4", "h6")),
        ("matrix", ("matrix.plus", "matrix.minus")),
    ):
        assert z[name + ".signal.T"][0].tolist() == list(map(ix, ("h5", *ref)))


def test_matching_controls_and_weak_quarter_veto_big_means():
    a = np.zeros((96, 5, 3))
    a[:, :, 0] = 1
    a[:, 1, 2] = -2
    a[:24, 2, 0] = 0
    a[:, 4, 0] = -1
    flags = np.array([True, True, True, False, True])
    assert r.directional(a, flags)["pass"] == [True, False, False, False, False]
    assert r.directional(-a, flags)["pass"] == [False] * 4 + [True]
    assert r.agree({"x": 1, "y": -1}, {"x": -1, "y": -1}) == {"x": 0, "y": -1}
