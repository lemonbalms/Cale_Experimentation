import json

import numpy as np

from experiments.cale import pivot_chord_report as r


def test_shared_letter_control_compares_loss_not_native_margin():
    x = {"full": {"native": np.array([4, 2]), "remove": np.array([3, 0])}}
    y = {"full": {"native": np.array([2, 4]), "remove": np.array([0, 3])}}
    assert r.advantage(x, y, "full").tolist() == [-1, 1]


def test_measure_target_uses_b_and_d_indices_not_j():
    panel = r.p.PANELS[0]
    top = [[33, 35], [35, 33]] * 32
    vals = [[10, 5]] * 64
    letters = np.zeros((64, 26))
    letters[::2, 1] = letters[1::2, 3] = 10
    letters[::2, 3] = letters[1::2, 1] = 5
    scores = {"top": top, "letters": letters.tolist(), "values": vals}
    words = [("KLMNOB", "KLMNOD")] * 96
    report = r.hinge.prev.measure([scores] * 3, words, False, panel)
    assert (report["lead"] == 5).all()
    assert np.array_equal(report["diff"], np.tile([5, -5], (96, 1)))


def test_replay_chord_with_shared_and_disjoint_controls():
    result = r.main()
    assert result == json.loads((r.p.ROOT / "pivot-chord.json").read_text())
    targets = [v for k, v in result["cells"].items() if k.startswith("BD.")]
    assert len(targets) == 8
    for v in targets:
        for scope, w in v["verdict"].items():
            if w["specific"]:
                assert w["effect"] and w["selective"]
                for m in ("loss", "cue"):
                    assert v["tests"][f"{m}.{scope}.shared.pos"]["pass"]
