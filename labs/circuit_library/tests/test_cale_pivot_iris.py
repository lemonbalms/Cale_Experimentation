import pytest

from experiments.cale import pivot_iris as p


def test_full_cube_uses_one_native_row():
    assert len(p.ARMS) == len(set(p.ARMS)) == 22
    assert all(p.arm(k, 0) == p.NATIVE for k in p.SOURCES)


def test_mixer_distinguishes_scale_and_gate():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_iris_gpu as g

    weights = (torch.zeros(16), torch.ones(2, 16), torch.ones(16, 2))
    h = torch.arange(32, dtype=torch.float32).view(2, 16) + 1.0
    states = {k: h * (i + 1) for i, k in enumerate((p.NATIVE, *p.SOURCES))}

    def native(x):
        a, b, c = g.m.parts(x, weights)
        return g.m.blend(a, b, c, weights[0])[:, None]

    z = g.corners(native, states, weights)
    assert torch.allclose(z["core.1"], 2 * z[p.NATIVE], atol=1e-5)
    assert torch.allclose(z["core.2"], 0.5 * z[p.NATIVE], atol=1e-5)
    assert torch.allclose(z["core.7"], z[p.NATIVE], atol=1e-5)
