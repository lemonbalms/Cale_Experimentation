import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_cassia_gpu as g


def test_intervention_preserves_endpoint_and_displaces_controls_equally():
    x = torch.zeros((64, 8), dtype=torch.bfloat16)
    y = x.clone()
    y[:, 1] = torch.arange(64, dtype=torch.float32) + 1
    arms, grams = g.controls(x, y)
    assert arms[0].equal(y) and g.flip(arms[3]).equal(y)
    assert arms[1].equal(-arms[2])
    for z, gram in enumerate(grams):
        assert gram[0][0] == float(y[z::2].double().square().sum())
        assert gram[0][1] == gram[0][2] == 0
        assert gram[0][0] == gram[1][1] == gram[2][2]
