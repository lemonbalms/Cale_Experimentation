import json

import numpy as np
import pytest

from experiments.cale import pivot_detour_report as d


def test_control_contrasts_respect_their_background_and_orientation():
    def state(n):
        return {"lead": np.full((96, 2), n)}

    data = {
        "1.head.clean": state(9),
        "1.head.changed": state(5),
        "1.plus.changed": state(2),
        "1.plus.restore.0": state(3),
        "1.positive.site.restore": state(5.5),
        "1.head.insert.0": state(6),
    }
    for source, mode, expected in (
        ("plus", "restore", 1),
        ("positive", "restore", 0.5),
        ("head", "insert", 3),
    ):
        x, y = d.outcome(data, "1", "site", mode, source, "lead")
        assert (x - y == expected).all()


def test_independent_verdict_preserves_both_pins_and_all_reversals():
    root = d.p.ROOT
    report = json.loads((root / "pivot-detour.json").read_text())
    assert report == d.main()
    assert report["tests"] == 608
    assert report["selected"] == {"site": "attention38", "part": None}
    for name, item in report["cells"].items():
        if name.endswith("_last"):
            assert len(item["strict"]) == 8 and len(item["comparisons"]) == 144
            for k, row in item["tests"].items():
                if row["scores"]:
                    assert row["eligible"] and row["source"] and row["readout"]
                    assert all(
                        x["pass"]
                        for label, x in item["comparisons"].items()
                        if label.startswith((k + ".lead.", k + ".diff."))
                    )
    row = json.loads((root / "pivot-394/detour-0.json").read_text())["rows"][0]
    d.validate(row)
    row["arms"]["plus"]["1"]["scores"]["clean"]["letters"][0][0] += 2
    with pytest.raises(ValueError, match="common baseline"):
        d.validate(row)
