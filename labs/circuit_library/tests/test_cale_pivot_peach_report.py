"""Algebraic identities, donor identity and cancellation controls."""

import numpy as np
import pytest

from experiments.cale import pivot_peach_report as r


def test_full_factorial_with_separate_paths_and_interaction():
    tensor = np.zeros((2, 9, 2))
    for mask in range(8):
        a, b, c = [int(bool(mask & k)) for k in (1, 2, 4)]
        tensor[:, mask, 1] = (
            10 + a + 2 * b + 3 * c + 5 * a * b + 7 * b * c + 11 * a * c + 13 * a * b * c
        )
    tensor[1] = tensor[1, :, ::-1].copy()
    values = r.contrasts(tensor)
    np.testing.assert_array_equal(values[0], -values[1])
    z = dict(zip(r.p.EFFECTS, values[0], strict=True))
    assert z == {
        "frozen": 10,
        "live": 52,
        "update": 42,
        "rms": 1,
        "gate": 12,
        "joint": 29,
        "rms_last": 30,
        "gate_last": 41,
        "gate_value": 2,
        "gate_rms": 3,
        "gate_joint": 7,
        "rms_both": 40,
        "gate_minus_rms": 11,
    }


def test_inactive_cue_cell_cannot_invalidate_fixed_context_comparison():
    cells = [{**dict.fromkeys(r.data.VIEWS, v), "ok": v != 1} for v in (8, 3, 4, 1)]
    vals = {k: r.compare(cells, u) for k, u in r.p.CUES.items()}
    assert vals["context_last"]["ok"] and vals["context_last"]["rows"] == 4
    assert vals["scalar_last"]["ok"] and vals["scalar_last"]["rows"] == 5
    assert not vals["interaction"]["ok"] and vals["interaction"]["rows"] == 2


def test_donor_alignment_depends_on_both_cue_and_ending():
    x = np.arange(384).reshape(96, 2, 2)

    def part(a, b):
        return {
            k: {"values": v}
            for k, v in (
                ("own", a),
                ("cross", b),
                ("opposite", a[:, ::-1]),
                ("foreign", np.roll(a, -3, axis=0)),
            )
        }

    bank = {"first": part(x, -x), "last": part(-x, x)}
    r.data.verify_mapping(bank)
    for k in ("cross", "opposite", "foreign"):
        saved = bank["first"][k]
        bank["first"][k] = {"values": x}
        with pytest.raises(ValueError, match="wrong " + k):
            r.data.verify_mapping(bank)
        bank["first"][k] = saved


def test_mismatched_rotation_or_zero_dose_rejected():
    row = {k: np.zeros((64, 9, 2)).tolist() for k in r.data.VIEWS}
    row.update(
        gram=np.zeros((64, 3, 3)).tolist(),
        values=np.zeros((64, 2)).tolist(),
        prediction=[0] * 64,
    )
    r.data.check_grid(row)
    row["minus"][0][0][0] = 8
    with pytest.raises(ValueError, match="no-op"):
        r.data.check_grid(row)
    row["values"][0][1] = 1
    row["minus"][0][8][1] = 3
    with pytest.raises(ValueError, match="rotation origin"):
        r.data.check_grid(row)
