"""Check isolated changes and rollback of the paired parameter edit."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_sorrel_gpu as g


def test_transplants_and_pooled_rotations():
    torch.manual_seed(541)
    torch.set_num_threads(1)
    x = torch.randn(64, 8192, dtype=torch.bfloat16)
    vector = torch.randn(8192, dtype=torch.float64)
    core, third = g.split(x, vector)
    native = g.prev.old.exchanges(x, vector)
    assert (x.double() + core + third).to(x.dtype).equal(native["plus3"])
    y = g.splice(x, x.flip(0))
    assert y[:, 2048:4096].equal(x[:, 2048:4096])
    assert y[:, :2048].equal(x.flip(0)[:, :2048])
    masks = torch.arange(64) % 2 == 0
    turns, gram = g.rotate(x, y, [masks, ~masks])
    gram = torch.tensor(gram)
    assert gram.shape == (2, 4, 3, 3) and not gram[:, 1].any()
    assert torch.isclose(gram[:, :, 0, 0].sum(), (x.float() - y.float()).square().sum())
    assert turns["actual"].equal(y)


def test_direct_steps_sum_to_target():
    torch.manual_seed(543)
    x = torch.randn(82, 6, 128, dtype=torch.bfloat16)
    y = torch.randn_like(x)
    y[0] = x[0]
    steps = list(g.paths(x, y))
    assert steps[-1][-1].equal(y[-1])
    assert steps[0][1].equal(steps[0][2])
    y[0] += 1
    with pytest.raises(Exception, match="identical starting token"):
        list(g.paths(x, y))


@pytest.mark.parametrize("pair", ["AC", "BD"])
def test_restores_rows_even_after_failed_read(tmp_path, pair):
    torch.manual_seed(540)
    head = torch.nn.Linear(2048, 48, bias=False, dtype=torch.bfloat16)
    rows = head.weight.detach().clone()
    vector = torch.randn(8192, dtype=torch.float64)
    states = {k: torch.randn(8, 2048, dtype=head.weight.dtype) for k in g.p.STATES}
    file = tmp_path / "restore.safetensors"
    scores = {}

    def fail(z):
        assert not head.weight.equal(rows)
        raise RuntimeError("pack failure")

    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="pack failure"):
            g.reader(head, pair, vector, file, True, states, scores, head, fail)
        assert head.weight.equal(rows)
        g.reader(
            head, pair, vector, file, False, states, scores, head, lambda x: x.tolist()
        )
    assert len(scores) == 18 and head.weight.equal(rows)
