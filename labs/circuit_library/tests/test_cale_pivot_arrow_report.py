import json

import numpy as np
import pytest

from experiments.cale import pivot_arrow_report as r


def test_geometry_separates_zero_and_group_from_item_matches():
    d = np.tile(np.eye(3), (96, 2, 2, 1, 1))
    assert r.turns(d)["group"]["matched"]
    d[0, 0, 0, 2, 2] = 0
    result = r.turns(d)
    assert result["individual"]["zeros"] == 1 and result["group"]["matched"]
    d[::3, 0, 0, 2, 2] = 0
    assert not r.turns(d)["group"]["matched"]
    d[0, 1, 0, 1, 2] = 4
    with pytest.raises(ValueError, match="gram"):
        r.validate_gram(d.tolist(), (96, 2, 2))


def test_loss_orientation_and_strict_gate_require_two_backgrounds():
    changes = dict.fromkeys(r.p.ARMS, 0.0)
    changes.update(
        {r.FULL: 2.0, "axis": 1.95, "rest": 0.2, "back_plus": 1.98, "back_minus": 1.99}
    )
    t = r.split_terms(changes)
    assert t["back_plus"] == pytest.approx(1.78)
    assert t["bound_hi"] > 0 and t["eq_rest_neg"] < 0
    terms = {
        m + "." + k: {"pass": bool(v > 0)}
        for m in ("loss", "cue", "lead")
        for k, v in t.items()
    }
    for cue in ("first", "last"):
        for tag in ("response", "common_pos", "common_neg", "random_pos", "random_neg"):
            terms[cue + "." + tag] = {"pass": True}
    verdict = r.decide(terms, True, True, True, False)
    assert verdict["relative"] and not verdict["equivalent"] and not verdict["specific"]
    terms["cue.back_minus"]["pass"] = False
    assert not r.decide(terms, True, True, True, False)["capture"]
    assert r.decide(terms, True, False, True, False)["reader_last"]


def test_first_question_does_not_relabel_endpoint_or_bd_reader():
    v = np.array([[1.0, 2.0]])
    zero = np.zeros_like(v)
    frame = {key: {"diff": zero, "lead": zero, "bd": zero} for key in r.p.ARMS}
    frame["B"] = {"diff": v, "lead": -v, "bd": 5 * v}
    terms, own = r.reader_terms(frame, 1)
    assert terms["response"].item() == 10 and own.item() == 2
    assert r.at([frame, frame], "loss", 1)["B"].item() == 2
    assert r.at([frame, frame], "cue", 1)["B"].item() == 0


def test_replay_independent_swaps():
    d = r.main()
    assert d == json.loads((r.p.ROOT / "pivot-arrow.json").read_text())
    assert len(d["frames"]) == len(d["cells"]) == 24
    for cell in d["cells"].values():
        if cell["verdict"]["specific"]:
            assert cell["gates"]["groups"] and cell["verdict"]["capture"]
