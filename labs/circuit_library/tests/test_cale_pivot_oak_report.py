"""Ensure the selection gates remain strict in the presence of damage or null effects."""

import numpy as np
import pytest

from experiments.cale import pivot_oak as p
from experiments.cale import pivot_oak_report as r


def outcome(c):
    a = np.zeros((96, 2, 9), float)
    a[..., 2] = c
    a[..., 0] = 2
    a[..., 4] = 1
    a[..., 5:] = [34, 32, c, 2] if c > 2 else [32, 34, 2, c]
    return a


def fixture(active):
    data = {p.NATIVE: {"native": {e: outcome(4) for e in p.CONDITIONS}}}
    for k in p.SOURCES:
        data[k] = {}
        for state in p.states(k):

            def y(edit, state=state, k=k):
                if active and k in p.SWAPS and state in ("live", "direct", "pair"):
                    return outcome(
                        {"protected": 1, "half": 2, "amplify": 6}.get(edit, 4)
                    )
                return outcome(1)

            data[k][state] = {e: y(e) for e in p.variants(k, state)}
    return {
        "data": data,
        "ok": np.ones((96, 2), bool),
        "truth": np.full((96, 2), 34),
        "alt": np.full((96, 2), 32),
        "input": {k: {"group": {"matched": True}} for k in p.SWAPS},
    }


def test_origin_drift_blocks_the_path_even_with_clean_answer_preservation():
    pair = [fixture(True), fixture(False)]
    assert r.preservation(pair)[0]

    def compare():
        return r.contrasts(pair, "core", 1, True, True)["verdict"]

    original = compare()
    assert all(
        original[k]
        for k in ("stream_pair", "recovery", "live", "direct", "pair", "loss", "raw")
    )
    assert not original["other"]
    pair[0]["data"]["core"]["drop"]["protected"] = outcome(1.75)
    later = compare()
    assert not later["live"] and not later["direct"] and not later["loss"]
    assert later["stream_pair"] and later["raw"]


def test_null_competition_and_bad_geometry_veto_specificity():
    pair = [fixture(True), fixture(False)]
    pair[0]["data"]["core.minus"]["pair"]["protected"] = outcome(5)
    verdict = r.contrasts(pair, "core", 1, True, True)["verdict"]
    assert verdict["live"] and not verdict["pair"]
    pair[1]["input"]["core"]["group"]["matched"] = False
    assert not any(r.contrasts(pair, "core", 1, True, True)["verdict"].values())
    pair[0]["data"][p.NATIVE]["native"]["plus"] = outcome(6)
    assert not r.preservation(pair)[0]


def test_ties_and_lost_answer_do_not_count_as_recoveries():
    f = fixture(True)
    f["data"]["core"]["pair"]["original"][0, :] = outcome(2)[0, :]
    f["ok"][1] = False
    counts = r.recover(f, "core")[0]
    assert counts["risk"] == [95, 95]
    assert counts["joint_only"] == [94, 94]
    assert counts["also_live"] == [94, 94]
    assert counts["original"]["other"] == [0, 0]


def test_rejects_edit_fingerprint_without_a_measured_arc():
    with pytest.raises(ValueError, match="weight identity"):
        r.d.geometry({"counts": [0, 0]})


def test_bootstrap_never_separates_wordings_of_a_stem():
    x = np.arange(96, dtype=float)
    obs = {"A": {"opposite": [x, -x, x, -x], "copies": [x] * 4}}
    result = r.ci.intervals(obs)["A"]
    assert result["opposite"] == [0.0, 0.0, 0.0]
    mean, lo, hi = result["copies"]
    assert mean == 47.5 and lo < 43 and hi > 52
