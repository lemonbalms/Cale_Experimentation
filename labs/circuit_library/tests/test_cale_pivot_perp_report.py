import json

import numpy as np
import pytest

from experiments.cale import pivot_perp_report as r


def test_invalid_direction_cannot_be_hidden_by_averaging_opposite_signs():
    rows = np.array(
        [
            [1.0, 0.0, 1.0, 0.04, 1.0, -0.04],
            [2.0, 1.0, 2.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    result = r.geometry(rows)
    assert not result["valid"] and result["bad"] == 1
    assert result["stationary"] == 1 and result["max_cosine"] == pytest.approx(0.04)
    rows[0, 3::2] = 0
    assert r.geometry(rows)["valid"]
    rows[1, 2] = 2.1
    assert not r.geometry(rows)["valid"]
    rows[2, 2] = 0.01
    with pytest.raises(ValueError, match="control length"):
        r.geometry(rows)


def test_cannot_spend_a_new_budget_or_overwrite_391():
    report = json.loads((r.p.ROOT / "pivot-perp.json").read_text())
    assert report == r.main()
    assert report["tests"] == 1092 + 48 * 4
    base = json.loads((r.p.ROOT / "pivot-bilinear.json").read_text())
    assert base["verdict"] == report["original"]
    for name, row in report["cells"].items():
        assert row["original"] == base["cells"][name]["verdict"]
        assert row["retained"] == 77
        for k in ("identity", "transfer", "strict", "clean"):
            assert row["original"][k] == row["sensitivity"][k]
        if not all(row["geometry"].values()):
            assert not row["sensitivity"]["mechanism"]
