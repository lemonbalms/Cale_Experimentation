"""Small real matrix checks for dose, weight undo and three readout stages."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_kiwi_gpu as gpu

path, p = gpu.path, gpu.p


def test_cross_stem_exchange_preserves_endings():
    ids = torch.tensor([32, 34, 34, 32, 32, 34])
    assert path.donors(ids).tolist() == [3, 2, 5, 4, 0, 1]
    with pytest.raises(ValueError, match="peer map"):
        path.donors(torch.tensor([32, 34, 32, 32]))


def test_equal_modulation_has_one_axis_and_no_contextual_gain():
    d = torch.tensor([1.0, -2.0], dtype=torch.float64)
    f = (
        torch.ones(1, 4, 2),
        2 * torch.ones(4, 4, 1),
        0.5 * torch.ones(4, 4, 2),
        torch.ones(4, 1),
    )
    axes = path.axes(d, f, torch.tensor([2, 3, 0, 1]))
    assert all(u.equal(axes["raw"]) for u in axes.values())
    z = path.forecast(d, f, torch.arange(4), torch.tensor([2.0, 3.0]))
    assert z == [[-4.0 * i] * 9 for i in range(4)]


def test_actual_scalar_column_cut_and_mixer_factorization():
    torch.manual_seed(509)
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
    switch = mat(n)
    ref["write"] = gpu.prior.palm.write(
        ref["routed"], path.column.project(ref["mid"], W), ref["gate"], ref["mlp_gain"]
    )
    peer = path.donors(torch.tensor([32, 34] * 32))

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

    def run(f):
        return path.trace(
            switch,
            W,
            u,
            3,
            ref,
            weights,
            peer,
            f,
            lambda x: x.tolist(),
            rotate,
            gpu.prior.palm.write,
            actual,
        )

    r = run(actual)
    assert saved.equal(W)
    assert set(r["controls"]) == set(p.DIRECT)
    for effect, source in p.DIRECT.items():
        assert r["controls"][effect]["plus"] == r["scores"][source]
        assert r["controls"][effect]["minus"] == r["scores"][effect]
    assert r["scores"]["host"] == r["scores"]["original_live"]
    # The projection vanishes on the unedited axis. Recomputing the source
    # after the edit can rotate the axis and leave a real frozen response.
    assert max(map(abs, r["weights"]["local"]["remaining"])) < 1e-7
    assert max(abs(x[7]) for x in r["predictions"]["local"]) > 1e-7
    assert max(abs(x[0]) for x in r["predictions"]["raw"]) < 1e-7
    for k in p.BASES:
        v = r["scores"]
        m = torch.tensor(v[k + "_frozen"]) - torch.tensor(v[k + "_source"])
        assert torch.allclose(
            m.double() @ u, torch.tensor(r["predictions"][k]).double()[:, 7], atol=1e-6
        )
    with pytest.raises(ValueError, match="source mixer"):
        run(lambda h: actual(h) + 0.01)
    assert saved.equal(W)
