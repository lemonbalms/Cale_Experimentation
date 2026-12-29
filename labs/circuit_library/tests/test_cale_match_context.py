"""An earlier number can affect only the second transferred candidate label."""

import hashlib

import numpy as np
import pytest

from experiments.cale import match_context as c


def sample():
    z = {}
    for mode in c.MODES:
        z[mode] = {}
        for arm in ("base", *c.p.ARMS):
            moved = mode != "pair-tag" and arm in c.ARMS
            win = np.full((96, 2, 16), int(moved))
            z[mode][arm] = {
                "win": win,
                "choice": win * 2.0 - 1.0,
                "margin": win * 6.0 - 3.0,
            }
    return z


def test_preregistered_identity_and_first_slot_follow_actual_question():
    plan = (c.p.ROOT / "MATCH_CONTEXT_PLAN.md").read_bytes()
    assert hashlib.sha256(plan).hexdigest() == c.PLAN_HASH
    rows = [r for seed in c.p.COHORTS["206"] for r in c.p.generate(seed)]
    first = c.first_slot(rows)
    assert first.shape == (96, 2, 16)
    assert not (first[..., :8] == first[..., 8:]).any()
    rows[0]["options"] = rows[0]["options"].copy()
    rows[0]["options"][3] = "xx"
    with pytest.raises(ValueError, match="outside"):
        c.first_slot(rows)


def test_reject_nonzero_first_label_or_different_first_label_lengths():
    n, l, p = (np.ones((8, 2)) for _ in range(3))
    sizes = dict(zip(c.MODES, [n, l, p], strict=True))
    with pytest.raises(ValueError, match="first tag"):
        c.matched_distances(sizes)
    n[:, 0] = 0
    assert c.matched_distances(sizes)["nonzero_second"] == 8
    p[5, 0] *= 0.9
    with pytest.raises(ValueError, match="first tag"):
        c.matched_distances(sizes)


def test_reversing_one_context_or_equivalent_rotations_prevents_joint_claim():
    z = sample()
    terms, diagnostics = c.terms(z)
    assert len(terms) == 40 and len(diagnostics) == 8
    assert c.decide(c.stats.tests(terms))["both"]
    z["number-tag"]["edit.n0"] = z["number-tag"]["edit"]
    z["pair-tag"]["keep"] = z["letter-tag"]["keep"]
    out = c.decide(c.stats.tests(c.terms(z)[0]))
    assert not out["both"] and not out["N-O.edit.choice"] and not out["L-P.keep.margin"]
    assert out["N-O.keep.choice"] and out["L-P.edit.margin"]


def test_block_sign_reversal_and_absolute_reduction_are_separate():
    z = sample()
    z["letter-tag"]["block"]["margin"][:] = -12
    x, d = c.terms(z)
    assert np.all(x["L-P.edit.margin.beats.block"] == 15)
    assert np.all(d["L-P.edit.margin.absolute_reduction"] == -3)


def test_averaging_cannot_hide_failure_at_the_later_pair():
    z = sample()
    z["number-tag"]["edit.n1"]["choice"][:, 1] = 1
    first = np.broadcast_to(np.arange(16) < 8, (96, 2, 16))
    out = c.analyze(z, first)
    assert out["pooled"]["both"] and not out["placements"]["both"]
    assert out["placements"]["N-O.edit.margin"]
    z["pair-tag"]["base"]["win"][0, 0, 0] = 4
    with pytest.raises(ValueError, match="different baseline"):
        c.analyze(z, first)
