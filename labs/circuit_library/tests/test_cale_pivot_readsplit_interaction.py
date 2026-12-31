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
    rows = [
        s.strip("| ").split(" | ")
        for s in path.read_text().splitlines()
        if s.startswith("| ")
    ][2:]
    assert len(rows) == len({r[0] for r in rows}) == 56
    for row in rows:
        assert len(row) == 9
        first, restore, avg, rest, total, diff, parallel, orthogonal = (
            float(value.split()[0]) for value in row[1:]
        )
        # Each printed value is rounded to four decimal places.
        assert avg + rest == pytest.approx(total, abs=0.00016)
        assert (first + restore) / 2 == pytest.approx(avg, abs=0.00011)
        assert first + parallel == pytest.approx(1, abs=0.00011)
        assert abs(first - restore) <= diff + 0.00016
        assert np.isfinite([diff, orthogonal]).all() and orthogonal >= 0


def has_measurements(root):
    files = [root / f"pivot-{name}.json" for name in ("lagtap", "readsplit")]
    files.extend(
        root / f"pivot-{n}/chain-{j}.json" for n in (771, 776) for j in range(3)
    )
    if not any(path.exists() for path in files):
        return False
    missing = [str(path.relative_to(root)) for path in files if not path.is_file()]
    assert not missing, f"Incomplete interaction inputs: {missing}"
    return True


def test_partial_measurements_fail_closed(tmp_path):
    assert not has_measurements(tmp_path)
    (tmp_path / "pivot-771").mkdir()
    (tmp_path / "pivot-771/chain-1.json").touch()
    with pytest.raises(AssertionError, match="pivot-lagtap.json"):
        has_measurements(tmp_path)


def test_table_matches_measurements():
    if not has_measurements(v.ROOT):
        pytest.skip("requires original 771 and 776 measurements")
    path = v.ROOT / "PIVOT_READSPLIT_INTERACTIONS.md"
    records = v.assess(v.ROOT)
    assert len(records) == 56 and path.read_text() == v.markdown(records)
    for x in records.values():
        assert x["avg"] + x["rest"] == pytest.approx(x["total"])
        assert x["first"] + x["parallel"] == pytest.approx(1)
        assert abs(x["first"] - x["restore"]) <= x["interaction"] + 1e-10
