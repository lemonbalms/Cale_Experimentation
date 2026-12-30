"""Regression cases for paired bands, ties and distinguishable mixer inputs."""

import numpy as np
import pytest

from experiments.cale import pivot_quince_choices as choices
from experiments.cale import pivot_quince_report as r

p = r.p


def test_a_flip_to_an_unrelated_token_is_not_a_transfer():
    def predict(ids, tie=False):
        rows = [[0] * 5 + [t, 0, 9, 9 if tie else 6] for t in ids]
        return choices.classify(rows, 32, 34)

    assert not predict([32, 32, 45, 34])["residual_rule"]
    assert not predict([32, 32, 34, 34], True)["strict_residual_rule"]
    assert predict([32, 32, 34, 34])["strict_residual_rule"]
    assert predict([32, 34, 32, 34])["strict_write_rule"]
    assert predict([32] * 4)["all_strict"]


def test_zero_stream_only_allowed_for_unchanged_skip():
    z = np.tile(np.eye(3), (96, 2, 4, 1, 1))
    assert r.data.dose(z, "write")["matched"]
    z[:, :, 1] = 0
    assert r.data.dose(z, "skip")["matched"]
    assert not r.data.dose(z, "write")["matched"]
    z[1::3, 0, 2, 2, 2] = 1.12
    assert not r.data.dose(z, "skip")["matched"]
    z[1, 0, 1] = np.eye(3)
    with pytest.raises(ValueError, match="unmoved"):
        r.data.dose(z, "skip")


def test_fixed_rival_and_new_winner_and_tied_bf16():
    z = np.array(
        [
            [8, 0, 10, 1, 7, 34, 32, 10, 8, 7],
            [8, 1, 10, 1, 10, 34, 39, 10, 10, 9],
            [6, 1, 8, 8, 4, 34, 35, 8, 8, 8],
        ],
        float,
    )
    x = r.data.metrics(z, np.array([32, 39, 34]), 34)
    assert x.tolist() == [[1, -2, 0, 0, 2], [1, 0, 0, 0, 2], [0, 0, 1, 0, 2]]
    assert r.masks(x)["near"].all()
    x[1, 1] = -2.125
    assert r.masks(x)["far"].tolist() == [False, True, False]


def case(near=32):
    x = np.zeros((96, 6))
    x[near:, :2] = 3
    x[:near, :2] = 1
    x[:, 2:4] = 1
    x[:, 5] = 34
    z = {k: x.copy() for k in r.data.NAMES}
    z["source"][:, :2] = -1
    z["source"][:, 2:4] = 0
    z["source"][:, 5] = 45
    for k in p.NULLS:
        for label in p.STATES:
            z[k + "." + label] = z["source"].copy()
    for group in p.GROUPS:
        for key in ("direct", "both"):
            z["actual." + key + group] = z["source"].copy()
    return z


def test_reversing_only_direct_and_resampling_by_stem():
    group = [case() for _ in range(8)]
    assert r.describe([case(0)] * 8, "near") == {"n": 0, "stems": 0}
    for band, n, margin in [("near", 256, 2), ("far", 512, 4)]:
        row = r.describe(group, band)
        assert row["n"] == n and row["stems"] == n // 8
        assert row["mean"][0][0][1] == margin
        assert row["flips"][0] == row["gains"][0] == [n, 0, 0]
        for key in ("direct3", "add_direct3", "both3"):
            j = list(p.EFFECTS).index(key)
            assert row["intervals"][0][j] == row["intervals"][1][j] == [margin, 1]
        for key in ("gate3", "add_gate3"):
            assert not any(row["flips"][list(p.EFFECTS).index(key)])


def test_exact_counts_retaining_empty_blocks_and_guarding_rare_bands():
    x = np.zeros((96, 16, 3, 5))
    x[:, :, 0] = 1
    keep = np.ones(96, bool)
    a, b = r.contrasts(x, keep, True)
    assert np.all(a["pass"]) and not np.any(b["pass"])
    assert a["p"][0][0][0] == 2**-96
    assert not np.any(r.contrasts(x, keep, False)[0]["pass"])
    keep[0:24] = False
    assert not np.any(r.contrasts(x, keep, True)[0]["pass"])
    x[:, :, 1] = -1
    assert not np.any(r.contrasts(x, np.ones(96, bool), True)[0]["pass"])


def test_pipeline_never_pools_endings_and_invalidates_one_bad_turn(monkeypatch):
    monkeypatch.setattr(r.data, "load", lambda _: (None, {}))

    def frame(jobs, i):
        return {"eligible": True}, {
            k: ({"matched": k != "joint" or i != 31}, [case(), case()]) for k in p.PATHS
        }

    monkeypatch.setattr(r.data, "frame", frame)
    monkeypatch.setattr(r, "draws", lambda _: np.ones((16, 96)))
    d = r.main()
    assert d["tails"] == 460800
    for c in "ABCD":
        v = d["votes"][c + ".last.joint.all"]
        assert v[0][0][1] == (7 if c in "BD" else 8)
        assert v[0][1][1] == v[0][0][1] and v[0][2][1] == 0
        assert d["votes"][c + ".last.joint.near"][0][0][1] == 0
