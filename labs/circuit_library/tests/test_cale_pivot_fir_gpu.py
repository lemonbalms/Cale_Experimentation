"""Synthetic pre-product and host-preservation unit tests."""

import pytest


def test_actual_bf16_product_and_both_one_sided_crosses():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_fir_gpu as m

    a = t.tensor([[[1.0, 3.0], [5.0, -2.0]]], dtype=t.bfloat16)
    b = t.tensor([[[2.0, 4.0], [-1.0, 3.0]]], dtype=t.bfloat16)
    z = m.starts(a, b, a, b)
    assert z["up"].tolist() == [[[1.0, 4.0], [5.0, 3.0]]]
    assert z["act"].tolist() == [[[2.0, 3.0], [-1.0, -2.0]]]
    shift = t.tensor([[[0.003, 0.011], [0.0, 1.0]]], dtype=t.float64)
    v, h = m.apply(a, shift)
    assert v.dtype == h.dtype == t.bfloat16
    assert h.tolist() == [[3.015625, -5.0]]
    assert m.apply(a, b.double() - a.double())[1].tolist() == [[8.0, -3.0]]
    assert a[0, 0, 0].item() == 1.0


def test_patching_one_factor_never_changes_its_neighbor():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_fir_gpu as m

    origin = t.zeros(2, 512, dtype=t.bfloat16)
    x = t.tensor([[2.0, 4.0], [5.0, 7.0]], dtype=origin.dtype)
    a, b, pair = [m.graft(origin, x, name) for name in m.p.FACTORS]
    assert (a + b).equal(pair)
    assert b[:, 82].equal(x[:, 1]) and a[:, 58].equal(x[:, 0])
    assert pair.count_nonzero() == 4 and not origin.any()


def test_decoder_rows_are_selected_by_name_from_the_full_calibration():
    pytest.importorskip("torch")
    from experiments.cale import pivot_fir_gpu as m

    rows = m.oak.p.EDITS
    bank = m.decoder_rows(rows, list(range(len(rows))))
    assert tuple(bank) == ("protected", "plus", "minus")
    assert list(bank.values()) == [("protected", 2), ("plus", 5), ("minus", 6)]
    with pytest.raises(ValueError):
        m.decoder_rows(rows[:3], range(3))
