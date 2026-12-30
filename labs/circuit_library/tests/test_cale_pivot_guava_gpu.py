"""Check reciprocal cue exchange, the RMS input of the gate and native undo."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_guava_gpu as gpu

path = gpu.path


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_own_cross_cache_and_replay(dtype):
    torch.manual_seed(517)
    torch.set_num_threads(1)

    def matrix(*shape):
        return (0.35 * torch.randn(*shape)).to(dtype)

    w = matrix(8, 6)
    head = matrix(11, 8)
    weights = matrix(32), matrix(8, 32), matrix(32, 8)

    def context():
        r = {
            "mid": matrix(64, 6),
            "z": matrix(64, 32),
            "routed": matrix(64, 8),
            "gate": matrix(64, 1),
            "mlp_gain": matrix(64, 4),
        }
        r["write"] = path.mango.palm.write(
            r["routed"], path.column.project(r["mid"], w), r["gate"], r["mlp_gain"]
        )
        return r, matrix(64, 6)

    r, sw = context()
    prior, ps = context()
    saved = w.clone()
    backup = r["mid"].clone()

    def raw(h):
        return torch.nn.functional.linear(h, head)

    def actual(h):
        return path.mix.blend(*path.mix.parts(h, weights), weights[0])

    def rotate(a, b):
        return {"plus": a, "minus": b}, []

    def trial(fn):
        return path.trace(
            r,
            sw,
            (prior, ps),
            w,
            2,
            weights,
            head[[1, 3]],
            fn,
            raw,
            lambda x: x.tolist(),
            rotate,
        )

    z = trial(actual)
    assert z["scores"]["host"] == z["scores"]["original_live"]
    assert w.equal(saved) and r["mid"].equal(backup)
    a = path.prev.scalars(r, sw, 2)
    b = path.prev.scalars(prior, ps, 2)
    for mat in gpu.p.MATRICES:
        for key, values in {
            "own": a,
            "cross": b,
            "return": a,
        }.items():
            item = z["records"][mat + "_" + key]
            assert item["values"] == values.tolist()
            assert item["minus"] == item["rows"]
            assert torch.tensor(item["plus"], dtype=torch.float64).std(1).max() < 1e-12
            assert torch.tensor(item["forecast"]).shape == (64, 3, 3)
            assert torch.tensor(item["norms"]).shape == (64, 4, 10)
            assert torch.tensor(item["misses"])[:, 0].max() == 0
            y = torch.tensor(item["rows"], dtype=torch.float64)
            true = torch.stack(
                (y[:, 0] - y[:, 13], y[:, 9] - y[:, 0], y[:, 12] - y[:, 13]), 1
            )
            if dtype == torch.float32:
                torch.testing.assert_close(
                    torch.tensor(item["forecast"], dtype=torch.float64)[:, 2],
                    true,
                    atol=2e-5,
                    rtol=1e-5,
                )
    with pytest.raises(ValueError, match="live mixer"):
        trial(lambda x: actual(x) + 0.5)


def test_single_stream_and_energy_are_separate_interventions():
    torch.manual_seed(521)
    weights = torch.randn(32), torch.randn(8, 32), torch.randn(32, 8)
    z = torch.randn(4, 32)
    u = z.clone()
    u[:, 8:16] *= 1.5
    a = path.mix.parts(z, weights)
    b = path.mix.parts(u, weights)
    out, y, obs = path.grid(a, b, weights, torch.randn(2, 8))
    assert out[2].equal(out[9]) and out[6].equal(out[0])
    for k in (1, 3, 4):
        assert out[k].equal(out[0]) and out[k + 4].equal(out[9])
    assert not out[10].equal(out[11])
    assert not torch.equal(y[:, 0], y[:, 9])
    q, c, e = obs[:3]
    assert torch.allclose(c, 4 * e, atol=1e-6)
    assert torch.allclose((q + c + e).rsqrt(), b[1].double())
