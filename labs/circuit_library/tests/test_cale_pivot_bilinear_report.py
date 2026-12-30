import json

import numpy as np
import pytest

from experiments.cale import pivot_bilinear_report as m
from experiments.cale import pivot_bilinear_view as view


def test_analytic_return_is_separate_from_a_measured_exchange():
    # (2 + t)(2 - t) has no interior return to the starting product.
    flat = np.array([[[2.0, 2.0, 2.75, 1.75], [3.0, 1.0, 2.0, 2.0]]])
    assert view.geometry(flat) == {
        "both_closer": 1,
        "opposite": 1,
        "together": 1,
        "crossings": 0,
        "median": None,
    }
    # (2 - 2t)(-1 - 3t) returns to -2 at t = 2/3.
    curved = np.array([[[2.0, -1.0, 1.5, -1.5], [0.0, -4.0, 0.0, 0.0]]])
    shape = view.geometry(curved)
    assert shape["median"] == pytest.approx(2 / 3) and shape["together"] == 1


def test_single_rounding_after_exact_interaction():
    x = np.array([[2.0, 2.0, 2.75, 1.75], [3.0, 1.0, 2.0, 2.0]])
    a = m.changed_values(x)
    assert a["linear"].tolist() == [5.0, 5.0]
    assert a["double"].tolist() == [4.625, 3.0]
    assert a["peer"].tolist() == [3.0, 4.0]


def test_intervention_cannot_use_a_counterfeit_product():
    row = json.loads((m.p.ROOT / "pivot-391/bilinear-0.json").read_text())["rows"][0]
    m.validate(row)
    row["extra"]["linear"]["value"][0] += 1
    with pytest.raises(ValueError, match="new product"):
        m.validate(row)


def test_confirmation_requires_all_four_cells_without_excluding_failures():
    saved = json.loads((m.p.ROOT / "pivot-bilinear.json").read_text())
    assert saved == m.main()
    assert len(saved["cells"]) == 8 and saved["tests"] == 1092
    final = [v for k, v in saved["cells"].items() if k.endswith("_last")]
    assert len(final) == 4
    for result in final:
        assert result["verdict"]["mechanism"] == all(
            v for k, v in result["verdict"].items() if k not in ("strict", "mechanism")
        )
        assert len(result["contrasts"]) == 73
    for key, outcome in saved["verdict"].items():
        assert outcome == all(result["verdict"][key] for result in final)
