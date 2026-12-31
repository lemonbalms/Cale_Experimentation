import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_cacao_gpu as g


def test_same_vectors_can_tie_only_on_rounded_readout():
    x = torch.tensor([[1.0, 1.0], [2.0, 1.0]], dtype=torch.bfloat16)
    w = torch.tensor([[1.0, 0.001], [1.0, 0.002]], dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0]])
    out = g.selected(x, w, ids)
    assert out[0, 1] > out[0, 0] and out[1, 0] > out[1, 1]
    assert out.bfloat16()[:, 0].equal(out.bfloat16()[:, 1])
    assert out.equal((x.double() @ w.double().T).gather(1, ids))
