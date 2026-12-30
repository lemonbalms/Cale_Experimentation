import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_caraway_replay as r


def test_only_the_selected_product_changes():
    f = r.patches(torch.zeros(2, 512), torch.ones(2, 512))
    assert set(f) == set(r.p.CELLS) and int(f["HH"].sum()) == 4
    assert f["HZ"].equal(f["HH"] - f["ZH"])
    assert f["HZ"][:, 223].all() and f["ZH"][:, 140].all()
    assert f["full"].all()


def test_float64_head_separates_output_rounding_at_identical_mixer_input():
    x = torch.tensor([[256, 0], [256, 0.25]], dtype=torch.bfloat16)
    w = torch.ones(2, dtype=x.dtype)
    y = r.dot(x, w)
    assert y.tolist() == [256.0, 256.25] and y.bfloat16().unique().numel() == 1
