import pytest

from experiments.cale import pivot_alignment as a


def test_only_batch_layout_changes():
    x = a.Study()
    for i in range(3):
        meta = x.metadata(i)
        assert meta.pop("alignment") == a.p.lab_plan.digest(a.ALIGNMENT)
        assert meta == a.p.Study("columns").metadata(i)


def test_reassign_native_after_using_identical_companion_batch():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_alignment_gpu as g

    h = t.ones(64, 5, 3)
    h[:4] = h[-4:] = 0
    row = {"reads": [[i, [0] + [1] * 14 + [0]] for i in (32, 33)]}
    out = g.reassign(h, row)
    assert out[:52].equal(h[:52]) and not out[52:].any() and h[52:60].all()
    assert row["discarded"] == [[1] * 2] * 2
    assert all(values == [0] + [1] * 12 + [0] * 3 for _, values in row["reads"])
    h[51] = 2
    with pytest.raises(ValueError, match="history drift"):
        g.reassign(h, row)
