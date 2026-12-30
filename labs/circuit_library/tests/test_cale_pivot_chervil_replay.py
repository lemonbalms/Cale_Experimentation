import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_chervil_replay as d


def test_no_response_is_host_even_when_other_baseline_differs():
    h, o = torch.arange(1, 9, dtype=torch.bfloat16).reshape(2, 2, 1, 2)
    cells = d.conditions(h, o, h, o)
    assert set(cells) == set(d.p.CELLS[:16])
    for k, v in cells.items():
        base = o if k in ("abs", "base") else h
        assert v.equal(base[0] * base[1])


def test_known_changes_swap_individual_products_and_factor_baselines():
    h, o = torch.arange(1, 9, dtype=torch.bfloat16).reshape(2, 2, 1, 2)
    x, y = h + 1, o - 1
    cells = d.conditions(h, o, x, y)
    assert cells["HH"].tolist() == [[8, 15]]
    assert cells["OO"].tolist() == [[-8, -5]]
    assert cells["OH"].tolist() == [[-8, 15]]
    assert cells["HO"].tolist() == [[8, -5]]
    assert cells["ZO"].tolist() == [[3, -5]]
    assert cells["guBase"].tolist() == [[16, 23]]
    assert cells["guStep"].tolist() == [[0, 3]]
    assert cells["base"].tolist() == [[40, 55]]


def test_physical_block_is_restored_on_failure():
    w = torch.arange(12).reshape(3, 4)
    before = w.clone()
    with (
        pytest.raises(RuntimeError, match="probe"),
        d.removed(w, 1, lambda: w.copy_(before)),
    ):
        assert not w[:, 1].any()
        assert w[:, [0, 2, 3]].equal(before[:, [0, 2, 3]])
        raise RuntimeError("probe")
    assert w.equal(before)


def test_frozen_reader_reproduces_analytic_product_without_donor(tmp_path):
    torch.manual_seed(585)
    weights = torch.randn(4, 2048).bfloat16().double()
    basis = d.a.axes.axes(weights)[2]
    bank = torch.randn(2, 4, dtype=torch.double)
    x = torch.randn(16, 2048).bfloat16()
    path = tmp_path / "local.safetensors"
    digest = d.reader.extract(path, weights, bank, basis)
    params = d.reader.read(path, digest)
    pred = d.reader.predict(x, *params)[:, 0]
    v = (x.double()[None] + (bank @ basis)[:, None]) @ weights[2:].T
    product = torch.nn.functional.silu(v[:, :, 0]) * v[:, :, 1]
    assert torch.allclose(pred, product[0] - product[1], rtol=1e-10, atol=1e-10)
    with pytest.raises(FileExistsError):
        d.reader.extract(path, weights, bank, basis)
    with pytest.raises(ValueError, match="changed"):
        d.reader.read(path, "unrelated")
