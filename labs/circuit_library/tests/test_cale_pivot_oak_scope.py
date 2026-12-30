"""Post hoc overlap of C suppression with and without the 404 response."""

import json

from test_cale_pivot_oak_audit import Trials, p


def test_first_item_suppression_persists_at_the_clamped_origin():
    data = [
        json.loads((p.ROOT / f"pivot-453/oak-{j}.json").read_bytes()) for j in range(3)
    ]

    def overlap(offset, kind):
        n, held, common = 0, 0, 0
        for i in range(offset, offset + 8, 2):
            trial = Trials(data, i, 1)
            live = trial.raw(kind, "live") >= 0.5
            fixed = trial.raw(kind, "drop") >= 0.5
            n += int(live.sum())
            held += int(fixed.sum())
            common += int((live & fixed).sum())
        return n, held, common

    assert overlap(8, "pulse") == (323, 368, 323)
    assert overlap(9, "pulse") == (381, 11, 11)
    assert overlap(8, "core") == (19, 23, 18)
    assert overlap(9, "core") == (382, 13, 13)
    assert overlap(1, "pulse") == (268, 335, 267)
