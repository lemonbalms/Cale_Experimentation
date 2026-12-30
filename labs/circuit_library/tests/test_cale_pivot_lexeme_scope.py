import json

import numpy as np

from experiments.cale import pivot_lexeme_scope_report as r


def test_subject_order_and_response_orientation_for_each_ending():
    words = [("AJ", "AB") if i % 2 == 0 else ("AB", "AJ") for i in range(96)]
    batches = [
        [[2 * i + int(x[-1] != "J")] for i in range(j, 96, 3) for x in words[i]]
        for j in range(3)
    ]
    for idx in (0, 1):
        selected = r.primary.prev.select(
            batches, [x[::-1] if idx else x for x in words]
        )
        assert np.array_equal(selected[:, 0], 2 * np.arange(96) + idx)
    scores = {
        edit + "." + head: {
            "diff": np.full((96, 2), int(head == "clean")),
            "lead": np.ones((96, 2)),
        }
        for edit in r.EDITS
        for head in r.p.HEADS
    }
    assert (r.response(scores, 1)["axis"]["loss"] == -1).all()
    assert (r.response(scores, 0)["axis"]["loss"] == 1).all()


def test_compare_against_matched_control_before_taking_last_minus_first():
    frames = {}
    for cue, q in (("first", 2), ("last", 5)):
        for word, s in (("Reply", 1), ("Answer", -1)):
            frames[cue, word] = {
                end: {
                    k: {metric: np.full(96, scale * s * q) for metric in r.MEASURES}
                    for k, scale in zip(r.EDITS, (0, 3, 1, 2), strict=True)
                }
                for end in r.ENDS
            }
    y = r.terms(frames)
    assert (y["gain.first.partner.back.plus"] == 4).all()
    assert (y["leadCue.J.forward.minus"] == 3).all()
    assert (y["byCue.J.back.neg"] < 0).all()
    assert (y["byEnding.last.forward.pos"] == 0.03).all()


def test_same_raw_sources_and_all_scope_contrasts():
    root = r.p.ROOT
    s = r.main()
    assert s == json.loads((root / "pivot-lexeme-scope.json").read_text())
    assert s["hashes"] == json.loads((root / "pivot-lexeme.json").read_text())["hashes"]
