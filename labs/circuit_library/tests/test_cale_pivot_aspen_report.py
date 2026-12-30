"""Check common score shifts, exact mixed paths, coverage and decoder controls."""

import json

import numpy as np
import pytest

from experiments.cale import pivot_aspen_report as r

p = r.p


def fake(i):
    letters = np.tile([ord(x) - 33 for x in p.PANELS[i // 8]], (96, 1))

    def make(n=30, width=None):
        x = np.zeros((96, 2, n))
        x[..., -4] = letters
        x[..., -3] = 66
        x[..., -2] = 1
        return x if width is None else np.repeat(x[:, :, None], width, axis=2)

    scores = {k: {q: make() for q in p.cells(k)} for k in (p.NATIVE, *p.sources(i))}
    return {
        "ok": np.ones_like(letters, bool),
        "ends": letters,
        "truth": letters,
        "eligibility": {"eligible": True},
        "input": {"group": {"matched": True}},
        "column": {k: {"valid": True} for k in (p.NATIVE, "core")},
        "values": {k: np.zeros_like(letters) for k in scores},
        "scores": scores,
        "paths": {k: {"full": make(9, 16), "parts": make(9, 64)} for k in p.SCENARIOS},
        "readout": {k: {q: make(9) for q in (*p.EDITS, "untouched")} for k in p.READS},
    }


def test_no_signal_never_qualifies(monkeypatch):
    monkeypatch.setattr(r.d, "load", lambda root: ([], {"geometry": {"matched": True}}))
    monkeypatch.setattr(r.d, "align", lambda jobs, i: fake(i))
    rec = r.main()
    assert rec["count"] == 12528
    assert '"pass": true' not in json.dumps(rec, allow_nan=False)


def test_orientation_requires_both_individual_and_centered_scores():
    a, b = fake(9), fake(8)
    y = a["scores"]["core"]["neg"]
    y[..., :26] += 3

    def check():
        return r.compare((a, b), "core", "fixed")["qualified"]

    assert not any(check()["raiseC"])
    y[..., 2] += 1
    y[..., 0] -= 4
    assert all(all(v) for v in check().values())
    a["scores"]["core"]["orth.neg"][..., 0] -= 2
    assert not any(check()["suppressA"])
    a["column"]["core"]["valid"] = False
    assert not any(check()["raiseC"])


def test_known_shared_input_translation_with_frozen_mixer():
    a, b = fake(9), fake(8)
    y = a["paths"]["fixed"]["parts"]
    ids = np.arange(64)
    y[..., 0] = -2 * (ids & 1) - 4 * ((ids >> 5) & 1) * (ids & 1)
    y[..., 2] = 2 * ((ids >> 1) & 1)
    out = r.paths((a, b), "fixed", "parts")
    assert out["effects"]["s0"]["value"][1] == [4, 0, 4]
    assert out["effects"]["gate"]["value"][1] == [2, 0, 2]
    assert out["net"][1] == [6, 2, 8]


def test_joint_output_edit_must_reconstruct_the_isolated_rows():
    a, b = fake(9), fake(8)
    a["readout"]["neg"]["joint"][..., 0] = 1
    with pytest.raises(ValueError, match="separate"):
        r.readers((a, b), True)
    a["readout"]["neg"]["A"][..., 0] = 1
    assert not any(r.readers((a, b), False)["effects"]["fixed"]["qualified"]["gap"])


def test_parameter_drift_and_missing_scores_are_rejected():
    x = np.array([[1, 0], [1, 0], [0, 1], [0, -1.0]])
    g = {"projection": [1, 1], "grams": [(x @ x.T).tolist()] * 2, "identity": "f" * 64}
    assert r.d.geometry(g)["matched"]
    x[2, 0] = 0.1
    g["grams"][1] = (x @ x.T).tolist()
    assert not r.d.geometry(g)["matched"]
    with pytest.raises(ValueError, match="indices"):
        r.d.score(np.zeros((64, 30)), (), 26)
