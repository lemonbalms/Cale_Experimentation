"""Exercise both rotation origins, all mixer vertices and disk recovery on error."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_pecan_gpu as g


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_corners_and_signed_controls(dtype):
    torch.manual_seed(533)
    torch.set_num_threads(1)
    vector = torch.randn(8192, dtype=torch.float64)
    x = torch.randn(8, 8192).to(dtype)
    y = g.exchanges(x, vector)
    assert list(y) == list(g.p.PATHS)
    assert torch.equal(y["plus3"][:, 6144:], g.prior.peer(x)[:, 6144:])
    assert y["cut"].equal(y["rest"])
    assert y["core"][:, :2048].equal(y["zero"][:, :2048])
    assert y["core"][:, 4096:6144].equal(y["two"][:, 4096:6144])
    for k, streams in g.p.PATHS.items():
        a = y["full"] if k == "cut" else x
        variants, gram = g.controls(a, y[k])
        for j in range(4):
            assert bool(torch.tensor(gram)[:, j].any()) == (str(j) in streams)
        if dtype == torch.float32:
            assert torch.allclose(
                (variants["plus"] + variants["minus"]) / 2, a, atol=1e-6
            )

    weights = tuple(
        (torch.randn(*shape) * 0.2).to(dtype) for shape in [(32,), (8, 32), (32, 8)]
    )

    def actual(z):
        return g.mix.blend(*g.mix.parts(z, weights), weights[0])

    a, b = [{"z": v[:, :32], "write": v[:, 32:64]} for v in [x, y["core"]]]
    states = g.grid(a, b, weights, actual, True)
    assert len(states) == 10
    assert states["write"].equal(actual(a["z"] + b["write"]))
    start = g.mix.parts(a["z"] + a["write"], weights)
    end = g.mix.parts(b["z"] + a["write"], weights)
    assert states["m1"].equal(g.mix.blend(end[0], *start[1:], weights[0]))


@pytest.mark.parametrize("pair", ["AC", "BD"])
def test_restores_rows_even_after_failed_read(tmp_path, pair):
    torch.manual_seed(534)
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
    assert len(scores) == 12 and head.weight.equal(rows)
