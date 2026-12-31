import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_hyssop_mixer as m


def test_exact_operands_and_reversed_mask():
    a = torch.arange(16.0).view(2, 8)
    b = torch.arange(4.0).view(2, 2)
    c = torch.ones(2, 4)
    x = (a, b, c)
    y = (a + 5, b + 10, c + 1)
    for k in range(8):
        z = m.reconstruct(x, y, k)
        assert z.equal(m.reconstruct(y, x, 7 - k))
        assert z.equal(
            a + 5 * (k % 2) + (b + 10 * (k // 2 % 2)).repeat(1, 4) * (1 + k // 4)
        )


def test_products_and_complements_use_native_mean():
    x = torch.arange(48.0).view(4, 1, 4, 3).bfloat16()
    y = x.flip(2) * 2
    for k in range(16):
        assert m.subset(x, y, k).equal(m.subset(y, x, 15 - k))
    assert m.subset(x, y, 9).equal(
        torch.stack((y[:, 0, 0], x[:, 0, 1], x[:, 0, 2], y[:, 0, 3])).mean(0)
    )


def test_two_signs_match_readout_length_without_using_scores():
    x = torch.zeros(4, 2048, dtype=torch.bfloat16)
    joint = x.clone()
    joint[:3, 0] = 4
    other = x.clone()
    other[[0, 1, 3], 12] = 0.125
    z, n = m.matched(x, joint, other)
    assert n == [[4, 4, 4], [4, 4, 4], [4, 0, 0], [0, 0, 0]]
    assert z[0, 0, 12] == 4 and z[1, 0, 12] == -4
    assert z[:, :, 0].count_nonzero() == 0
