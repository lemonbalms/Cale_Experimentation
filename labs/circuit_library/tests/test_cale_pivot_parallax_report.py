"""Synthetic checks for score preservation and per-list direction alignment."""

import numpy as np
import pytest

from experiments.cale import pivot_parallax as p
from experiments.cale import pivot_parallax_data as data
from experiments.cale import pivot_parallax_report as r


def test_offset_separates_constant_shift_without_using_answer_labels():
    x = np.array([[[[4.0, 1.0], [0.0, 5.0]]], [[[2.0, 8.0], [7.0, 4.0]]]])
    e = x + np.array([[[[0.25, -1.0], [2.0, -1.0]]], [[[0.0, -4.0], [-3.0, 1.0]]]])
    a = data.offset(x, e, "anchor")
    z = data.offset(x, e, "bias")
    assert np.array_equal(a[0], x[0]) and np.array_equal(z[0], e[0])
    assert np.array_equal(a[1] - a[0], e[1] - e[0])
    assert np.array_equal(z[1] - z[0], x[1] - x[0])
    assert np.array_equal(a + z - x, e)
    with pytest.raises(ValueError):
        data.offset(x, e, "unknown")


def fixture_row(words, pos):
    correct = [ord(w[pos]) - 33 for pair in words for w in pair]
    letters = np.zeros((64, 26))
    letters[np.arange(64), np.array(correct) - 32] = 8
    vals = {
        "letters": letters.tolist(),
        "top": [[v, 100] for v in correct],
        "values": [[8, 6]] * 64,
    }
    outputs = {
        "other": [
            [100 if i in (33, 35) else i for i in correct],
            [6 if i in (33, 35) else 8 for i in correct],
        ],
        **{m: letters[:, [1, 3]].tolist() for m in p.READERS},
    }
    return {
        "coefficient": [float(i == 33) for i in correct],
        "turns": dict.fromkeys(p.CONTROLS, [np.diag([1.0, 1.0, 1.0]).tolist()] * 64),
        "held": dict.fromkeys(data.HELD, vals),
        "scores": dict.fromkeys(p.ARMS, vals),
        "geometry": {},
        "restored": p.prior.HEAD,
        "reader": dict.fromkeys(p.STATES, outputs),
    }


def test_frame_alignment_and_third_rival_survive_reversed_endpoint_order():
    jobs = [
        [fixture_row(p.pairs()[j:96:3], 0), fixture_row(p.pairs()[j:96:3], -1)]
        for j in range(3)
    ]
    f, g = (data.align(jobs, i) for i in (1, 0))
    assert np.all(f["coeff"] == [1, 0]) and f["asked"] and not g["asked"]
    assert data.read(f, "original", "raw")["C"].all()
    assert not data.read(g, "original", "raw")["lost"].any()
    q = f["logits"]["clamped"]["erase"]
    q[:, :, :] = 5
    q[0, 0] = [6, 1]
    q[0, 1] = [7, 2]
    q[1, 0] = [7, 7]
    v = data.read(f, "erase", "raw")
    assert v["other"].sum() == 189 and v["ties"].sum() == 2 and v["T"].sum() == 1
    g["logits"]["clean"]["erase"][1, 1] = [8, 1]
    assert data.read(g, "erase", "raw")["lost"].sum() == 1
    row = jobs[0][1]
    data.validate(row, 1)
    row["reader"]["clean"]["other"][1][0] = 7.0
    with pytest.raises(ValueError, match="top competitor"):
        data.validate(row, 1)


def test_all_contrasts_counted_including_ineligible_cells():
    ones = np.ones((96, 2), dtype=bool)
    zeros = np.zeros_like(ones)
    x = {"C": ones, "T": zeros}
    f = {"coeff": ones.astype(float), "arms": dict.fromkeys((*p.ARMS, *data.HELD), x)}
    s = {
        "C": np.stack([ones, zeros]),
        "T": np.stack([zeros, ones]),
        "gap": np.stack([ones, zeros]).astype(float),
    }
    matched = dict.fromkeys(p.CONTROLS, True)
    after = {method: [s] * 3 for method in data.METHODS}
    a, b = [r.route(f, f, 0, False, matched, paired) for paired in (False, True)]
    assert not any(a["verdict"].values()) and not any(b["verdict"].values())
    assert (r.count(a), r.count(b)) == (20, 32)
    assert r.count(r.response(s, after, 0, True, True, True)) == 49
    assert r.count(r.asymmetry(f, s, after, True)) == 24


def test_strong_pooled_sign_fails_if_one_block_has_no_positive_difference():
    family = r.Family()
    assert not family.check("uneven", np.repeat([1, 1, 1, 0], 24))
    assert family.tests["uneven"]["p"] < 0.025 / p.FAMILY
    assert family.check("even", np.ones(96))
