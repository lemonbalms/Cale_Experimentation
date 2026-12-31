"""CPU checks for the same tensor arithmetic used by the GPU workers."""

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_chicory_bridge as br


@pytest.mark.parametrize("flat", [False, True])
def test_projection_hook_is_local(flat):
    x = torch.zeros(64, 64, 4096, dtype=torch.bfloat16)
    v = torch.ones(64, 128, dtype=x.dtype)
    u = x.flatten(0, 1) if flat else x
    y = br.intervene(u, 22, v)
    assert y.shape == u.shape
    assert not x.any()
    assert y.view_as(x)[:, -1, 22 * 128 : 23 * 128].equal(v)
    assert y.count_nonzero() == 64 * 128
    with pytest.raises(ValueError, match="head layout"):
        br.intervene(u, 20, v)


def test_orthogonal_and_energy_at_both_placements():
    x = torch.zeros(4, 128, dtype=torch.bfloat16)
    y = x.clone()
    y[:, 0] = torch.arange(1, 5)
    arms, geo = br.rotated(x, y)
    assert arms[0].equal(y)
    assert arms[1].equal(-arms[2])
    for mat, energy in zip(geo, (10, 20), strict=True):
        assert mat == [[energy, 0, 0], [0, energy, -energy], [0, -energy, energy]]
    assert br.rotated(x, x)[0].count_nonzero() == 0


def test_pairing_and_bf16_order():
    def vec(a):
        return torch.tensor([a], dtype=torch.bfloat16)

    r = {"start": vec(256), "attention": vec(-256), "mlp": vec(-256)}
    s = {"start": vec(35), "attention": vec(1), "mlp": vec(120)}
    assert br.source(r, s).item() == 0
    assert br.compose(vec(256), {"attention": vec(-256), "mlp": vec(1)}).item() == 1
    x = torch.zeros(2, 4096)
    y = x.clone()
    y[0, 22 * 128] = 3
    stats = br.coupling(x, y, -2 * y)
    assert stats["22"] == [[9, 36, -18], [0, 0, 0]]
    assert stats["21"] == stats["23"] == [[0, 0, 0]] * 2
