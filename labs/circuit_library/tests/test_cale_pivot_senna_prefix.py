import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_senna_prefix as pre


def test_every_row_uses_its_own_native_order():
    rng = torch.Generator().manual_seed(625)
    start = torch.randn((5, 19), generator=rng).bfloat16()
    u, v = torch.randn((2, 73, 5, 19), generator=rng).bfloat16().unbind()
    out = pre.replay(start, u, v)
    for k, row in enumerate(out):
        x = start
        for i in range(len(u)):
            b = (i == k, i != k - 73, i <= k - 146, k == 220)[k // 73]
            x = x + (v[i] if b else u[i])
        assert torch.equal(x, row)
    with pytest.raises(ValueError, match="write shape"):
        pre.replay(start, u, v[:-1])
