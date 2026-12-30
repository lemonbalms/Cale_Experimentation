import json

import numpy as np
import pytest

from experiments.cale import pivot_lexeme_report as r


def test_orientation_and_leave_one_out_are_distinct():
    a = {
        k: {"lead": np.full(96, v)}
        for k, v in zip(r.p.EDITS, [10, 7, 8, 9, 6, 11, 13, 7], strict=True)
    }
    x = r.contrasts(r.changes(a, "lead", -1))
    assert (x["whole"] == 3).all()
    assert (x["remove"] == 2).all()
    assert (x["rescue"] == 3).all()
    assert (x["axis"] == 4).all()
    assert (x["plus"] == 7).all()
    assert (x["minus"] == 1).all()


def test_dose_audit_includes_both_controls_and_zero_input():
    rows = np.ones((96, 8))
    rows[0] = rows[:, 6:] = 0
    assert r.dose(rows)["pass"]
    rows[50:, 6] = 0.2
    assert not r.dose(rows)["pass"]
    rows[:, 6] = 0
    rows[1:, 5] = 1.1
    assert not r.dose(rows)["pass"]


def test_preserve_reduction_misses_and_reject_inconsistent_axis_lengths():
    gap = np.full((64, 4), 0.0)
    gap[:, 1] = 4
    live = gap.copy()
    live[3, 1] += 0.03125
    block = np.zeros((64, 2, 4))
    block[:, 0, 0] = 1
    geom = np.ones((64, 8))
    sample = {
        "controlled": gap,
        "logits": {"native": live},
        "reduced": True,
        "block": block,
        "geometry": geom,
    }
    audit = r.precision([sample])
    assert audit["live"]["single_rounding_misses"] == audit["changed"] == 1
    assert audit["controlled"]["single_rounding_misses"] == 0
    assert audit["axis_norm"] == 4
    assert not r.bf16_values(np.array([1.0001]))
    geom[2, 2] = 0.9
    with pytest.raises(ValueError, match="single axis"):
        r.precision([sample])


def test_do_not_pass_an_axis_when_either_direction_or_control_fails():
    complete = {k: {key: np.ones(96) for key in r.METRICS} for k in r.p.EDITS}
    empty = {k: {"lead": np.ones((96, 2))} for k in r.SCORES}
    cell = (
        {"eligible": True, "dose": {"pass": True}},
        complete,
        empty,
        np.zeros((96, 4)),
    )
    grouped = [{"first": cell, "last": cell}] * 2
    terms, signs = r.analyze_pair(grouped)
    assert len(terms) == 202 and len(signs) == 24
    test = {k: {"pass": True} for k in terms}
    assert r.verdict(test, grouped)["gain"]["axis"]
    test["back.gain.minus"]["pass"] = False
    assert not r.verdict(test, grouped)["gain"]["axis"]
    assert r.verdict(test, grouped)["clean.lead"]["axis"]
    cell[0]["dose"]["pass"] = False
    assert not r.verdict(test, grouped)["clean.lead"]["axis"]


def test_donor_reciprocity_and_corrupt_projection():
    items = json.loads((r.p.ROOT / "pivot-400/lexeme-0.json").read_text())["rows"]
    orig = items[0]
    donor = items[r.p.partner(0)]
    r.validate(orig, donor)
    donor["gains"]["rest"][1][1] += 0.25
    with pytest.raises(ValueError, match="reciprocity"):
        r.validate(orig, donor)


def test_recompute_all_held_out_contrasts_and_check_cue_gate():
    report = r.main()
    assert report == json.loads((r.p.ROOT / "pivot-lexeme.json").read_text())
    for panel in report["panels"].values():
        for group in panel.values():
            for metric in ("clean.diff", "loss.diff"):
                verdict = group["verdict"]
                assert verdict[metric]["cue"] == (
                    verdict["eligible"]
                    and all(
                        test["pass"]
                        for key, test in group["tests"].items()
                        if metric + ".cue." in key
                    )
                )
                if verdict[metric]["axis"]:
                    assert verdict["dose"] and verdict["eligible"]
