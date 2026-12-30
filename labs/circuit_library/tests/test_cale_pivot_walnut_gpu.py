"""Check isolated changes and rollback of the paired parameter edit."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_walnut_gpu as g


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_conditional_projection_arms_keep_their_background(dtype):
    torch.manual_seed(537)
    torch.set_num_threads(1)
    x = torch.randn(16, 8192, dtype=dtype)
    vector = torch.randn(8192, dtype=torch.float64)
    states = g.exchanges(x, vector)
    assert states["H"].equal(x)
    assert states["PTR"].equal(g.prior.path.swap(x, 13))
    for edge, (a, b, part) in g.p.EDGES.items():
        origin, target = states[a], states[b]
        turns, gram = g.old.controls(origin, target)
        for j, m in enumerate(torch.tensor(gram).sum(0)):
            assert bool(m.any()) == (j in ((0, 2) if part in "PR" else (3,))), edge
        assert turns["actual"].equal(target)
    for key in ("P", "PR"):
        observed = states[key + "S"][:, 6144:].double()
        base = x[:, 6144:].double()
        u = g.axis3(vector)
        expected = base + ((g.prior.peer(base) - base) @ u)[:, None] * u
        assert observed.equal(expected.to(dtype).double())
        assert states[key + "U"][:, 6144:].equal(g.prior.peer(observed).to(dtype))
    y = states["T"][:, 6144:]
    turns, gram = g.mixed_controls(x[:, 6144:], y)
    assert tuple(turns) == g.p.NULLS
    assert torch.tensor(gram).shape == (16, 3, 3)


@pytest.mark.parametrize("pair", ["AC", "BD"])
def test_restores_rows_even_after_failed_read(tmp_path, pair):
    torch.manual_seed(540)
    head = torch.nn.Linear(2048, 48, bias=False, dtype=torch.bfloat16)
    rows = head.weight.detach().clone()
    vector = torch.randn(8192, dtype=torch.float64)
    states = {k: torch.randn(8, 2048, dtype=head.weight.dtype) for k in g.p.READER}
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
    assert len(scores) == 15 and head.weight.equal(rows)
