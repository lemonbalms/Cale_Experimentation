import pytest

from experiments.cale import crossing_geometry as g


def test_constant_shift_is_reversible_without_altering_letter_contrasts():
    torch = pytest.importorskip("torch")
    from experiments.cale import crossing_offset as m

    y = torch.arange(4).repeat(3)
    w = torch.eye(4, dtype=torch.double)
    centers = w - 0.25
    perm = torch.tensor([2, 3, 0, 1])
    x = centers.T[y] + torch.arange(4, dtype=torch.double)
    delta = w[perm] - w
    b = delta @ x.mean(0)
    letters = m.measure(x, y, w, centers, delta, b, perm)
    g.validate("237", letters)
    scores = g.pool(k["contrast"] for k in letters.values())
    assert scores["centered"] == 0 and scores["reverse"] == 2 * scores["raw"] > 0
    letters["A"]["contrast"]["residual_sq"]["centered"] = 1
    with pytest.raises(ValueError, match="parallelogram"):
        g.validate("238", letters)
