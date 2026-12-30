"""Test the signed interventions away from the model checkpoint."""

import pytest


def test_dose_switch_keeps_the_target_background():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_beech_gpu as b

    x = t.tensor([[3.0, 7.0], [1.0, 8.0], [4.0, 3.0], [10.0, 0.0]])
    y = t.tensor([[8.0, 0.0], [5.0, 2.0], [2.0, 0.0], [1.0, 1.0]])
    axis = t.tensor([1.0, 0.0], dtype=t.float64)
    d = b.doses(x, y, axis)
    assert d["core"].tolist() == [-2.0, 2.0, 6.0, -6.0]
    assert d["cross"].tolist() == [-3.0, 3.0, -1.0, 1.0]
    assert d["pulse"].eq(36).all() and d["reverse"].eq(-36).all()
    assert b.doses(y, x, axis)["core"].equal(d["cross"])


def test_transfer_changes_only_two_products_and_preserves_the_host():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_beech_gpu as b

    host = t.arange(2048).reshape(4, 512).to(t.bfloat16)
    donor = host.clone()
    donor[:, 58] += 48
    donor[:, 82] -= 16
    change = (donor.double() - host.double())[:, [58, 82]]
    assert b.transfer(host, change).equal(donor)
    other = t.zeros_like(host)
    assert b.transfer(other, change).double().equal(donor.double() - host.double())
    assert other.eq(0).all()
    with pytest.raises((IndexError, RuntimeError)):
        b.install(host, change.to(host.dtype), [58, 512])
