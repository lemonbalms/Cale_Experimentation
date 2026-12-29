import numpy as np
import pytest

from experiments.cale import pivot_report as r


def test_full_vocabulary_guard():
    one = {
        "letters": [[2.0, 3.0] + [0.0] * 24 for _ in range(8)],
        "top": [[30, 33] for _ in range(8)],
        "values": [[4.0, 3.0] for _ in range(8)],
    }
    scores = r.row("ACDB", one)
    assert (
        scores["outside"].sum() == 8
        and scores["native"].sum() == scores["other"].sum() == 0
    )
    assert np.array_equal(scores["gap"][0], [-2, -1])
    one["top"][0][1] = 32
    with pytest.raises(ValueError):
        r.row("ACDB", one)


def test_weaker_direction_matters_more_than_the_stronger_one():
    keys = ["other", "native", "swing"]

    def group(v):
        return {k: np.full((24, 4, 2), v, dtype=float) for k in keys}

    trial = {"clean": group(0)}
    for i in r.p.LEVELS:
        for tag in r.p.EDITS:
            trial[f"{i}.{tag}"] = group(0)
    trial["7.span1"] = group(200)
    trial["7.span2"] = group(1)
    trial["11.cross1"] = trial["11.cross2"] = group(4)
    trial["11.decoy"] = group(-1)
    trial["15.span1"] = trial["15.span2"] = group(3)
    _, best = r.evaluate(trial)
    assert best["min"] == 3 and best["layer"] == 15 and best["size"] == 7
