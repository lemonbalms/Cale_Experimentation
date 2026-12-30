import json

import numpy as np
import pytest

from experiments.cale import pivot_phrase_report as r


def test_crossover_keeps_the_two_simple_effects_and_interaction_separate():
    a, b, c, d = [np.full(96, v) for v in (3, 4, 11, 14)]
    y = r.factorial([a, b, c, d])
    assert (y["verb0.pos"] == 8).all()
    assert (y["reply1.pos"] == 3).all()
    assert (y["interaction.pos"] == 2).all()
    assert (y["dominance.verb0.pos.reply1.pos"] == 5).all()
    assert (y["dominance.reply0.pos.verb0.pos"] == -7).all()


@pytest.mark.parametrize("arm", r.m.ARMS)
def test_common_gain_and_readout_directions_are_independent(arm):
    def data(level):
        sign = 1 if arm.endswith("insert") else -1
        raw = {}
        for label, gap in zip(r.p.EDITS, (5, -5, 4, -11, 1, -1), strict=True):
            for suffix, v in (
                ("0", 40),
                ("1", 40 - sign * level * (8 if label == "swap" else 4)),
                ("s2", 20 - sign * level * gap),
                ("s4", 20),
            ):
                raw[label + "." + suffix] = {
                    k: np.full((96, 2), v) for k in ("lead", "diff")
                }
        return raw

    y, _ = r.reader(data(1), data(0), arm)
    assert (y["matched.lead.pos"] == 8).all()
    assert (y["matched.lead.neg"] == 12).all()
    assert (y["cue.pos"] == 8).all()
    assert (y["weight.lead.minus"] == -6).all()
    assert (y["direct.lead.pos"] == 4).all()


def test_validate_all_subsets_and_reject_misplaced_controls():
    root = r.p.ROOT
    rec = json.loads((root / "pivot-399/phrase-0.json").read_text())["rows"][0]
    r.validate(rec)
    rec["gains"]["both2"][0][3] += 0.125
    with pytest.raises(ValueError, match="matched gains"):
        r.validate(rec)
    rec["gains"]["both2"][0][3] -= 0.125
    rec["block"][0][1][3] += 2
    with pytest.raises(ValueError, match="rotated"):
        r.validate(rec)


def test_recompute_every_paired_contrast_and_the_frozen_selection():
    out = r.main()
    assert out == json.loads((r.p.ROOT / "pivot-phrase.json").read_text())
    assert len(out["words"]) == 21
    for panel in out["panels"].values():
        for key in panel["cells"]:
            assert panel["cells"][key]["matched_path"] == (
                all(panel["cells"][key][cue]["eligible"] for cue in ("first", "last"))
                and all(
                    test["pass"]
                    for k, test in panel["tests"].items()
                    if k.startswith(key + ".")
                    and ".weight." not in k
                    and ".direct." not in k
                )
            )
