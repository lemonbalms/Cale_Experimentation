"""Check reciprocal cue exchange, the RMS input of the gate and native undo."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_cocoa_gpu as gpu

path = gpu.path


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_own_cross_cache_and_replay(dtype):
    torch.manual_seed(525)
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
        r["write"] = path.prev.mango.palm.write(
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
    assert set(z["scores"]) == {
        "host",
        *(m + "_" + k for m in gpu.p.MATRICES for k in gpu.p.BEHAVIOR),
    }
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
            assert torch.tensor(item["forecast"]).shape == (64, 6, 3)
            assert torch.tensor(item["norms"]).shape == (64, 4, 11)
            assert torch.tensor(item["misses"]).shape == (64, 12)
            y = torch.tensor(item["rows"], dtype=torch.float64)

            true = torch.stack(
                (y[:, 0] - y[:, 23], y[:, 1] - y[:, 0], y[:, 22] - y[:, 23]), 1
            )
            assert torch.tensor(item["streams"]).shape == (64, 4, 3, 3)
            if dtype == torch.float32:
                torch.testing.assert_close(
                    torch.tensor(item["forecast"], dtype=torch.float64)[:, 5],
                    true,
                    atol=2e-5,
                    rtol=1e-5,
                )
    with pytest.raises(ValueError, match="live mixer"):
        trial(lambda x: actual(x) + 0.5)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pack_at_boundaries_and_both_signs(bits):
    torch.manual_seed(526)
    x = torch.randn(64, 2048)
    x[0, :8] = torch.tensor(
        [0.0, 1.0, -1.0, 0.125, -0.125, 1 - 2**-9, 1 + 2**-8, -1 - 2**-8]
    )
    base, codes = path.cache.encode(x, bits)
    assert codes.dtype == torch.uint8 and codes.numel() * 8 == bits * x.numel()
    y = path.cache.decode(base, codes, bits)
    assert y[0, 0] == 0
    assert ((y - x).abs() <= path.cache.spacing(base) / (2 << bits)).all()
    assert codes.shape == (64, 2048 * bits // 8)
    with pytest.raises(ValueError, match="record"):
        path.cache.decode(base, codes[:, :-1], bits)


def test_exact_binary_spacing_on_bf16_halfway_values():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exponents = torch.arange(-18, 2, device=device)
    x = (2.0**exponents).float() * (1 + 1 / 256)
    v = path.cache.spacing(x.bfloat16())
    assert v.cpu().tolist() == [2.0 ** (k - 7) for k in range(-18, 2)]
    assert ((x.double() - x.bfloat16().double()) / v == 0.5).all()
    path.cache.encode(x, 2)


def test_recompute_gate_with_one_term_omitted():
    torch.manual_seed(526)
    weights = torch.randn(32), torch.randn(8, 32), torch.randn(32, 8)
    x = torch.randn(4, 32)
    y = x.clone()
    y[:, 24:] *= 1.5
    a, b = [path.mix.parts(z, weights) for z in (x, y)]
    inv, t = path.scales(a, b)
    assert inv["solo3"].equal(inv["solo03"]) and inv["solo3"].equal(b[1])
    assert inv["dot3"].equal(inv["dot03"]) and inv["energy3"].equal(inv["no_dot3"])
    assert inv["solo0"].equal(a[1]) and inv["rest03"].equal(a[1])
    assert not inv["dot3"].equal(inv["energy3"])
    assert torch.allclose(t[:, :, 1], 4 * t[:, :, 2], atol=1e-6)
    out, _, _ = path.grid(a, b, weights, torch.randn(2, 8))
    assert not out["live_no_dot3"].equal(out["no_dot3"])
    assert out["live_no_dot3"].equal(out["live_no_dot03"])
