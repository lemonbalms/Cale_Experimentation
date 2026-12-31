"""Synthetic controls for crossed masks, both directions and nontrivial recovery."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_sluice_report as r


def test_complement_can_fail_while_the_single_transfer_is_large():
    a = np.ones(192)
    e = {k: 0 * a for k in r.p.CUBE}
    e.update(mix31=a, mix12=a * 0.9, mix19=a * 0.7)
    tests = r.prior.assess(r.tests_for_cube(e), True)
    assert tests["failed"]["mix12"] == ["stop"]
    e["mix19"] *= 0
    assert "mix12" in r.prior.assess(r.tests_for_cube(e), True)["passed"]
    assert not r.prior.assess(r.tests_for_cube(e), False)["passed"]


def test_null_split_is_not_a_positive_reconstruction():
    a = np.ones(192)
    e = {k: 0 * a for k in r.p.ARMS}
    err = {k: 0 * a for k in r.p.ARMS}
    err.update({k + "Logit": a * 0.1 for k in r.p.MASKS})
    err.update(native=a, tip=a, tipOff=0 * a)
    z = {k: a for k in r.p.WEIGHTS}

    def failure():
        return r.prior.assess(r.score_tests(e, err, z, z), True)["failed"]["tipSum"]

    assert failure() == ["off", "onlyUseful", "offIncomplete"]
    err.update(tip=0.6 * a, tipOff=0.3 * a)
    assert not failure()


def test_block_holdout_and_sign_checks():
    a = np.ones(192)
    e = {k: a * 0 for k in r.p.CROSS}
    e.update(tip=a, axis=0.8 * a, mean=0.7 * a, rest=0.2 * a)
    assert all(v["pass"] for v in r.cross(e, a))
    e["roll"][96:] = 0.75
    assert [v["pass"] for v in r.cross(e, a)] == [True, False]


def test_vector_error_rejects_forged_baseline_and_endpoint():
    d = np.ones((64, 256))
    err = np.zeros((32, 64))
    row = {"signal": {"delta": d, "errors": err}}
    with pytest.raises(ValueError, match="displacement"):
        r.verify.signal(row)
    err[0] = 256
    r.verify.signal(row)
    err[-1, 4] = 0.2
    with pytest.raises(ValueError, match="displacement"):
        r.verify.signal(row)


def test_nonzero_direction_requires_displacement():
    with pytest.raises(ValueError, match="no head"):
        r.geometry(np.zeros((32, 192, 2, 2, 2, 2)), None, None, True)


def test_full_private_report(tmp_path):
    path = r.p.ROOT / "pivot-sluice.json"
    if not path.is_file():
        pytest.skip("requires local raw runs")
    doc = r.run(r.p.ROOT)
    assert doc["results"]["tests"] == 1140
    out = tmp_path / path.name
    r.stats.write(out, doc)
    assert out.read_bytes() == path.read_bytes()
    assert json.loads(path.read_bytes())["tokens"] == list(r.verify.TOKENS)
