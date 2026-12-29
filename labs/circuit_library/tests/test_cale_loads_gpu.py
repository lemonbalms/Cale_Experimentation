"""A sorted zero-padding replay cannot use another sentence's values or token order."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import loads_gpu as g


@pytest.mark.parametrize("n", [94, 95])
def test_replay_exposes_just_target_and_counts(n):
    x = torch.arange(8 * n).view(-1, 1).float()
    idx = torch.arange(8 * n * 8).view(8 * n, 8) % 60
    w = torch.full((8 * n, 8), 1 / 8)
    args = x, idx, w
    h = torch.bincount(idx[n:].flatten(), minlength=256)

    class Expert:
        def forward(self, x, indices, w):
            assert torch.equal(x[:n], args[0][:n])
            assert torch.equal(indices[:n], idx[:n])
            assert torch.equal(w[:n], args[2][:n])
            if len(x) > n:
                assert torch.equal(
                    indices[n:].flatten(), idx[n:].flatten().sort().values
                )
                assert not x[n:].any() and not w[n:].any()
            return x

    for counts in (None, h):
        assert torch.equal(g.alternate(Expert(), args, n, counts), x[:n])
    assert x[n:].min() == n and w.min() == 1 / 8
