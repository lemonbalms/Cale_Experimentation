"""Small real matrix checks for dose, weight undo and three readout stages."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_pear_gpu as gpu

path, p = gpu.path, gpu.p


def test_clipping_and_reflection_track_orientation_and_ties():
    v = torch.zeros(4, 8, 2, 3, dtype=torch.bfloat16)
    v[:, 0, 1, 2] = torch.tensor([4.0, -4.0, 0.0, 2.0])
    d = torch.tensor([-6.0, 6.0, -2.0, -1.0])[:, None].repeat(1, 2)
    z = path.variants(v, {s: {"cross": d} for s in ("switch", "native")}, 1, "cross")
    assert z["q25"].tolist() == [1.0, -1.0, 0.0, 0.5]
    assert z["sw_clip"].tolist() == [4.0, -4.0, 0.0, 1.0]
    assert z["nt_clip"].equal(z["host"])
    assert z["sw_reverse"].equal(-z["sw_drop"])
    assert z["nt_reverse"].tolist() == [-2.0, 2.0, -2.0, 1.0]


def test_actual_scalar_column_cut_and_mixer_factorization():
    torch.manual_seed(505)
    torch.set_num_threads(1)
    n = 64

    def mat(*shape):
        return torch.randn(*shape) * 0.25

    W = mat(8, 6)
    saved = W.clone()
    u = torch.arange(1, 9, dtype=torch.float64)
    u /= u.norm()
    ref = {
        "z": mat(n, 32),
        "mid": mat(n, 6),
        "gate": mat(n, 1),
        "mlp_gain": mat(n, 4),
        "routed": mat(n, 8),
    }
    weights = mat(32), mat(8, 32), mat(32, 8)
    grid = mat(n, 8, 2, 3)
    grid[:, 0, 1, 2] = ref["mid"][:, 3]
    terms = gpu.lime.parts(grid)
    vals = path.variants(grid, terms, 1, "cross")

    def actual(h):
        x = h.view(n, 4, 8)
        z = (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)).flatten(1) * (
            1 + weights[0]
        )
        low = torch.nn.functional.linear(z[:, None], weights[1]) / 4
        gate = torch.nn.functional.linear(
            torch.nn.functional.silu(low), weights[2]
        ).sigmoid()
        return (z * gate[:, 0]).view(n, 4, 8).mean(1)

    def rotate(x, y):
        return {"plus": x, "minus": y}, []

    def write(_, s, g, a):
        return (s * g.sigmoid()).repeat(1, 4)

    def score(x):
        return x.tolist()

    def run(f):
        return path.trace(vals, W, u, 3, ref, weights, f, score, rotate, write, actual)

    r = run(actual)
    assert saved.equal(W)
    assert r["weights"]["remaining"] < 1e-6
    assert set(r["controls"]) == set(p.DIRECT)
    for effect, source in p.DIRECT.items():
        assert r["controls"][effect]["plus"] == r["scores"][source]
        assert r["controls"][effect]["minus"] == r["scores"][effect]
    assert r["scores"]["restore"] == r["scores"]["host"]
    assert r["scores"]["edit_restore_live"] == r["scores"]["edit_host_live"]
    assert r["scores"]["original_restore_value"] != r["scores"]["restore"]
    with pytest.raises(ValueError, match="source mixer"):
        run(lambda h: actual(h) + 0.01)
    assert saved.equal(W)
