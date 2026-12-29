"""Falsifiable paths must fail when another position or direction works as well."""

from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import hinge_report as r


def fixture():
    p = r.p
    y = np.zeros((96, 16), int)
    y[:, 1] = y[:, 4] = 1
    z = {}
    for k in (*map(str, p.ROWS), *p.SITE, *p.PATH, *p.AUX):
        second = k in ("1", "4", "lu", "suffix", "u.keep", "u.rescue") or (
            ".block" in k and k != "u.block"
        )
        z[k] = np.tile(
            [0.0, 3.0, 1.0, 0.0] if second else [3.0, 0.0, 1.0, 0.0], (96, 1)
        )
    direction = {"cos": [[[0.1]], [[-0.12]]], "length": [[13.0]], "error": 0.0}
    log = {
        "prefix23": [1, 0],
        "outside24": [0, 5],
        "only_u": False,
        **{k: direction for k in ("edit", "keep", "block")},
    }
    return y, z, [deepcopy(log) for _ in range(96)]


def test_control_performing_just_as_well_rejects_path_without_rejecting_site():
    y, z, logs = fixture()
    report = r.assess(z, y, logs, z, "solo")
    assert report["path"] and report["site"] and report["joint"]["all_four"] == 96
    for alternative in ("v.keep", "u.keep0", "w.block", "u.block1"):
        alt = z.copy()
        alt[alternative] = z["u.keep" if "keep" in alternative else "u.block"]
        a = r.assess(alt, y, logs, z, "solo")
        assert a["site"] and not a["path"]
    logs[0]["edit"]["cos"][0][0][0] = -0.95
    assert not r.assess(z, y, logs, z, "solo")["site"]


def test_any_score_drift_rejects_even_if_winner_unchanged():
    y, z, logs = fixture()
    alt = deepcopy(z)
    alt["0"][0, 0] += 0.125
    with pytest.raises(ValueError, match="replay"):
        r.assess(alt, y, logs, z, "split")
    z["u.rescue"][33, 2] += 0.125
    with pytest.raises(ValueError, match="restoration"):
        r.assess(z, y, logs, z, "split")


def test_block_and_keep_on_different_lists_do_not_count_as_joint():
    y, z, _ = fixture()
    z["u.block"][:48] = z["lu"][:48]
    z["u.keep"][48:] = z["l"][48:]
    joint = r.joint(z, y)
    assert joint["switched"] == 96
    assert joint["keep_on_switch"] == joint["block_on_switch"] == 48
    assert joint["all_four"] == 0


def test_descriptive_split_preserves_empty_strata_and_joint_denominator():
    y, z, logs = fixture()
    groups = r.prefix_breakdown(z, y, logs)["by_before_u_at_24"]
    assert groups["changed"]["lists"] == 0
    assert groups["equal"]["all_four"] == 96
    logs[1]["outside24"][0] = 4
    z["u.keep"][1] = z["l"][1]
    groups = r.prefix_breakdown(z, y, logs)["by_before_u_at_24"]
    assert groups["changed"]["lists"] == 1
    assert groups["changed"]["all_four"] == 0
    assert groups["equal"]["all_four"] == 95


def test_batch_records_include_the_same_location_flag_without_permutations():
    rows = [
        {"prefix23": [54, 68], "outside24": [0, 38], "only_u": False} for _ in range(96)
    ]
    assert r.diagnostics(rows, True)["only_u"] == 0
    rows[9]["only_u"] = True
    with pytest.raises(ValueError, match="location check"):
        r.diagnostics(rows, True)


def test_saved_items_reproduce_the_published_decision_and_all_paired_tests():
    root = r.p.ROOT
    assert len(r.p.history()) == 9744
    audit = r.main(root)
    assert audit == r.preflight.read(root / "hinge-audit.json")
    assert len(audit["hashes"]) == 12
    for group in audit["groups"].values():
        assert "tests" not in group["batch"]
        for mode in r.p.MODES[:2]:
            assert len(group[mode]["tests"]) == 45
            assert group[mode]["joint"]["lists"] == 96
