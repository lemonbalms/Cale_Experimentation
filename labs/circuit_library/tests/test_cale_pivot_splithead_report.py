import json
from copy import deepcopy

import numpy as np
import pytest

from experiments.cale import pivot_splithead_report as r


def test_underlying_scores_have_distinct_reference_contexts():
    data = {
        "clean": np.full((96, 2), 8.0),
        "h": np.full((96, 2), 1.0),
        "h:repair.gate": np.full((96, 2), 4.0),
        "h:insert.gate": np.full((96, 2), 6.0),
    }
    for mode, loss in (("total", 7), ("insert", 2), ("repair", 3)):
        assert (r.effect(data, "h", mode, "gate") == loss).all()


def test_control_comparison_only_credits_shared_errors():
    arms = {}
    for key, fail in (("h", 60), ("h.positive", 0), ("h.negative", 20)):
        arms[key] = np.ones((96, 2), dtype=bool)
        arms[key][:fail] = False
        arms[key + ":repair.gate"] = np.ones((96, 2), dtype=bool)
    tests = r.strict(arms, "h", "repair")
    assert tests["own"]["for"] == 60 and tests["own"]["pass"]
    assert not tests["positive"]["pass"] and tests["positive"]["eligible"] == 0
    assert not tests["negative"]["pass"] and tests["negative"]["eligible"] == 20


def test_rejects_an_invalid_moment_or_omitted_control():
    row = json.loads((r.p.ROOT / "pivot-389/splithead-0.json").read_text())["rows"][0]
    r.validate(row)
    bad = deepcopy(row)
    bad["arms"]["all"]["response"][0][2] = [2, 3, 1]
    with pytest.raises(ValueError, match="paired factor"):
        r.validate(bad)
    del row["geometry"]["stream.negative"]
    with pytest.raises(ValueError, match="source geometry"):
        r.validate(row)


def test_four_cells_reproduce_all_prespecified_comparisons():
    report = json.loads((r.p.ROOT / "pivot-splithead.json").read_text())
    assert report == r.main()
    assert 0 < report["tests"] <= r.p.FAMILY
    assert set(report["verdict"]) == set(r.p.SITES)
    for site, verdict in report["verdict"].items():
        cells = [x for x in report["cells"].values() if "decisions" in x]
        assert len(cells) == 4
        for k, v in verdict.items():
            assert v == all(cell["decisions"][site][k] for cell in cells)
