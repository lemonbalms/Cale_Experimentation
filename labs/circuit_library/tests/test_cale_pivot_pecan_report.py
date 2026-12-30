"""Tests that distinguish top ties, rescue, controls and shifted-minus-host effects."""

import numpy as np
import pytest

from experiments.cale import pivot_pecan as p
from experiments.cale import pivot_pecan_data as data
from experiments.cale import pivot_pecan_report as report


def scores():
    # Strict A, strict C, top tie resolved to C, unrelated unique top.
    raw = np.array(
        [
            [7, 2, 6, 0, 0, 32, 34, 7, 6, 6],
            [5, 2, 6, 0, 0, 34, 32, 6, 5, 6],
            [6, 2, 6, 0, 0, 34, 32, 6, 6, 6],
            [6, 2, 5, 0, 7, 37, 32, 7, 6, 5],
        ]
    )
    return data.measure(raw, np.full(4, 32), 32)


def test_full_vocab_ties_are_not_wins():
    y = scores()
    assert y[:, 0].tolist() == [1, 0, 0, 0]
    assert y[:, 1].tolist() == [1, -1, 0, -1]
    assert y[:, 2].tolist() == [0, 1, 0, 0]
    assert y[:, 5].tolist() == [0, 0, 1, 0]
    assert y[:, 6].tolist() == [32, 34, 34, 37]


def test_control_origins_and_readout_attenuation():
    host, peer, tie, _ = [np.tile(z, (96, 1)) for z in scores()]
    blocks = {name: {k: host for k in data.names(name)} for name in p.PATHS}
    row = blocks["full"]
    for k in ("skip", "joint"):
        row["actual." + k] = peer
    x = report.changes(blocks, "full", True)
    assert np.all(x[:, 3, 0, 4] == 1)
    assert not x[:, :11, 1:].any()
    assert np.all(x[:, report.effects("full").index("diff_skip"), 0, 2] == -1)
    # All three erase variants restore the same original-answer winner.
    assert np.all(x[:, report.effects("full").index("erase_skip"), :, 2] == -1)
    cut = report.changes(blocks, "cut", True)
    assert np.all(cut[:, 3, :, 4] == -1)
    assert np.all(cut[:, 0, :, 0] == 1)
    row["actual.joint"] = tie
    assert not report.changes(blocks, "full", True)[:, 3, 0, 4].any()
    assert not report.changes(blocks, "core", False)[:, 3, 0, 4].any()
    row["reader.actual.host"] = peer
    assert np.all(
        report.changes(blocks, "full", True)[
            :, report.effects("full").index("diff_skip"), 0, 2
        ]
        == -2
    )


def test_dose_failure_in_one_worker_and_one_ending_is_retained():
    d = np.zeros((96, 2, 4, 3, 3))
    d[:, :, [0, 2]] = np.eye(3)
    assert data.dose(d, "core")["matched"]
    d[1::3, 1, 2, 1, 1] = 1.11
    assert not data.dose(d, "core")["matched"]
    d[1::3, 1, 2] = 0
    assert data.dose(d, "core")["zero"] == [[1, 1, 2]]
    d[:, :, 3] = np.eye(3)
    with pytest.raises(Exception, match="unmoved stream"):
        data.dose(d, "core")
    assert not data.parameter({"gram": np.ones((3, 3))})
    assert data.parameter({"gram": np.eye(3)})


def test_paired_gate_rejects_shared_changes_one_bad_block_and_ineligible_results():
    v = np.zeros((96, 3, 3, 5))
    v[:, :, 0, :] = 1
    v[:, 1, 1, :] = 1
    v[:24, 2, 0] = 0
    keep = np.ones(96, bool)
    a, b = report.contrasts(v, keep, True)
    assert np.asarray(a["pass"])[:, 0].tolist() == [True, False, False]
    assert not np.any(b["pass"])
    assert not np.any(report.contrasts(v, keep, False)[0]["pass"])


def test_joint_bootstrap_and_four_corner_retention():
    host, peer, _, _ = [np.tile(z, (96, 1)) for z in scores()]
    r = {k: host for k in data.names("zero")}
    for k in ("skip", "joint"):
        r["actual." + k] = peer
    y = report.changes({"zero": r}, "zero", True)
    s = report.summarize([r] * 8, "zero", True, [y] * 8)
    assert s["follow"] == {"actual": 768, "plus": 0, "minus": 0}
    assert np.array(s["intervals"])[:, 3, 4].tolist() == [1, 1]
    assert s["scores"]["actual.skip"]["to_peer"] == 768
    assert s["complete_stems"]["actual"] == 96
    partial = {**r, "actual.skip": peer.copy()}
    partial["actual.skip"][0] = host[0]
    small = report.changes({"zero": partial}, "zero", True)
    mixed = report.summarize([partial] + [r] * 7, "zero", True, [small] + [y] * 7)
    assert mixed["follow"]["actual"] == 767 and mixed["complete_stems"]["actual"] == 95
    assert len(report.effects("core")) == 18
