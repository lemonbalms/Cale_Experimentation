import numpy as np
import pytest

from experiments.cale import pivot_readsplit_interaction as v


def test_exact_redundancy_and_additivity():
    x = np.ones((192, 2))
    g = v.decompose(x, x / 4, 3 * x / 4, x * 0)
    assert g["first"] == g["restore"] == g["avg"] == 0.75
    assert g["interaction"] == 0 and g["rest"] == 0.25
    g = v.decompose(x, x, x, x * 0)
    assert g["first"] == 0 and g["restore"] == 1 and g["interaction"] == 1
    assert g["avg"] == g["rest"] == 0.5
    with pytest.raises(ValueError):
        v.decompose(x * 0, x, x, x)


def test_difference_between_orthogonal_and_opposite_changes():
    a = np.tile([1, 0], (192, 1))
    b = np.tile([0, 1], (192, 1))
    g = v.decompose(a, b, a, b)
    assert g["orthogonal"] == 1 and g["parallel"] == 0
    f = v.decompose(a, -a, a, -a)
    assert f["orthogonal"] == 0 and f["parallel"] == -1


def test_complete_table():
    path = v.ROOT / "PIVOT_READSPLIT_INTERACTIONS.md"
    if not path.exists():
        pytest.skip("needs both panels")
    records = v.assess(v.ROOT)
    assert len(records) == 56 and path.read_text() == v.markdown(records)
    for x in records.values():
        assert x["avg"] + x["rest"] == pytest.approx(x["total"])
        assert x["first"] + x["parallel"] == pytest.approx(1)
        assert abs(x["first"] - x["restore"]) <= x["interaction"] + 1e-10
