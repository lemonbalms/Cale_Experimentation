import json
from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_corners_report as c


def test_bfloat_rounding_uses_even_mantissa_at_both_ties():
    a = np.array([1 + 1 / 256, 1 + 3 / 256, -1 - 3 / 256, 0.0, -2.125])
    assert c.bf16(a).tolist() == [1.0, 1 + 2 / 128, -1 - 2 / 128, 0.0, -2.125]


def test_two_positive_input_transfers_can_reverse_the_product():
    # Both factors move towards (3, 1). The product rises while the target falls.
    recipient = np.array([[2.0, 2.0, 2.75, 1.75]])
    peer = np.array([[3.0, 1.0, 3.0, 1.0]])
    t = c.decompose(recipient, peer)
    assert t["gate"][0] == -1.5 and t["up"][0] == 0.5
    assert t["interaction"][0] == 0.1875 and t["rounding"][0] == 0
    assert t["total"][0] == t["unrounded"][0] == -0.8125
    v = c.corners(recipient)
    assert v["gate"][0] == 5.5 and v["up"][0] == 3.5 and v["both"][0] == 4.8125


def test_published_trace_and_pilot_replay():
    root = c.p.ROOT
    report = json.loads((root / "pivot-corners.json").read_text())
    assert c.main() == report
    assert len(report["pilot"]["cells"]) == 8
    assert len(report["cells"]) == 6
    for cell in report["cells"].values():
        for rec in cell["data"]["J"].values():
            a = rec["ratio"]
            assert a["gate"] + a["up"] + a["interaction"] + a[
                "rounding"
            ] == pytest.approx(a["total"])
    prior = json.loads((root / "pivot-389/splithead-0.json").read_text())["rows"][0]
    trace = json.loads((root / "pivot-390/corners-0.json").read_text())["rows"][0][
        "trace"
    ]
    bad = deepcopy(trace)
    bad["h5"]["repair.gate"][0][1] += 1
    with pytest.raises(ValueError, match="corner mismatch"):
        c.validate(bad, prior)
    bad = deepcopy(trace)
    bad["h5"]["insert.gate"][0][2] = 1e10
    with pytest.raises(ValueError, match="column geometry"):
        c.validate(bad, prior)
    bad = deepcopy(trace)
    bad["h5"]["insert.gate"][0][4] += 100
    with pytest.raises(ValueError, match="score displacement|column geometry"):
        c.validate(bad, prior)
    bad = deepcopy(trace)
    bad["h5"]["factors"][0][2] += 128
    with pytest.raises(ValueError):
        c.validate(bad, prior)
