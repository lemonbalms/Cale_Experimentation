"""Tests require PyTorch but use only CPU tensors."""

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_crossflow_bridge as b
from experiments.cale import pivot_crossflow_gpu as gpu


def test_rotations_separate_stream_order_and_hidden_axes():
    z = torch.zeros(2, 8192, dtype=torch.float64)
    z[:, 0] = 1
    z[:, 2048] = 2
    v = b.motions(z)
    assert torch.equal(v[1], torch.cat([z[:, 4096:], -z[:, :4096]], dim=1))
    assert v[3][0, 1024] == -1 and v[3][0, 3072] == -2 and v[5][0, 5120] == 1
    assert v[1::2].equal(-v[2::2])
    assert (v.square().sum(2) == 5).all()
    a = torch.zeros(2, 2, 2048)
    a[:, :, 0] = 1
    gram = torch.tensor(b.span(a, v))
    assert (gram[:, :, 0] == 5).all()
    assert (gram[:, :3, 1] == 5).all()
    assert not gram[:, 3:, 1].any()
    with pytest.raises(ValueError, match="even"):
        b.rotate(torch.zeros(4, 3), 1)


def test_stream_product_and_gain_cannot_be_transposed():
    x = torch.zeros(64, 2048, dtype=torch.bfloat16)
    x[:, 1] = 3
    gain = torch.arange(4, dtype=x.dtype).expand(64, 4)
    y = b.pre.product(x, gain)
    assert y[0, 1::2048].tolist() == [0, 3, 6, 9]
    with pytest.raises(ValueError, match="factor"):
        b.pre.product(gain, x)


def test_head_translation_logs_rounding_and_exact_self_transfer():
    base = torch.zeros(3, 128, dtype=torch.bfloat16)
    change = base + 1
    translated, errors = b.transfer(base, base, change)
    assert translated.equal(change) and errors == [[128, 0]] * 3
    translated, errors = b.transfer(base + 256, base, change)
    assert translated.equal(base + 256) and errors == [[128, 128]] * 3
    with pytest.raises(ValueError, match="block"):
        b.block(None, [])


def test_replay_preserves_the_axes_and_scores():
    assert gpu.br is b.br and gpu.score is gpu.shared.score
    assert gpu.propagate is gpu.shared.propagate
