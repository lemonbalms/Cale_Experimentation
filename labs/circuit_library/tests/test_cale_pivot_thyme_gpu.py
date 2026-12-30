"""Exercise the live path and clamp on a decoder with known increments."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_thyme_gpu as g


class TestLayerStub(torch.nn.Module):
    __test__ = False

    def __init__(self):
        super().__init__()
        self.mlp_hyper_connection = torch.nn.Identity()

    def forward(self, x):
        return 3 * self.mlp_hyper_connection(x + 1)


def test_open_layer_does_not_cancel_downstream_recomputation(monkeypatch):
    monkeypatch.setattr(g.port.st, "forward", lambda layer, batch, x: layer(x))
    x = torch.ones(6, 4, 8)
    native = {"a": x[:, -1], "m": 4 * x[:, -1]}
    donor = {"a": 2 * x[:, -1], "m": 3 * x[:, -1]}
    model = TestLayerStub()
    for mode, y in [("a", 9), ("m", 5), ("am", 6), ("undo", 6), ("early", 6)]:
        out, z = g.drive(model, None, x, 38, mode, "actual", native, donor, {})
        assert (z == y).all() and (out[:, :-1] == 6).all()
    out, z = g.drive(model, None, 2 * x, 38, "cut", "actual", native, donor, {})
    assert (z == 7).all() and model(x).equal(6 * x)


def test_rotated_changes_are_matched_even_if_origins_differ():
    torch.manual_seed(545)
    origins = [torch.randn(16, 64, dtype=torch.float64) for _ in range(3)]
    donor = torch.randn_like(origins[0])
    moves = {
        k: g.replace(x, x + 1, donor, k) - (x + 1)
        for k, x in zip(g.p.VARIANTS, origins, strict=True)
    }
    mask = torch.arange(16) % 2 == 0
    grams = torch.tensor(g.geometry(moves, [mask, ~mask]))
    assert grams.shape == (2, 4, 3, 3)
    assert torch.allclose(grams[..., 0, 0], grams[..., 1, 1], rtol=1e-5)
    assert grams[..., 0, 1:].abs().max() < 1e-4


def test_energy_shares_and_alignment_keep_the_pair_together():
    torch.manual_seed(546)
    a = torch.randn(79, 8, 8192)
    b = torch.randn_like(a)
    b[0] = a[0]
    u = g.prior.g.axis(torch.randn(8192, dtype=torch.float64))
    slots = [{"trail": list(t)} for t in (a, b, a, b)]
    d = g.trajectory(slots, u)
    ref = g.screen.measure(a, b, u)
    for k in ("P", "T"):
        z = torch.tensor(d["03"][k], dtype=torch.float64).sum(0)
        assert torch.allclose(z[1:] / z[0], torch.tensor(ref[k], dtype=z.dtype))
        assert not torch.tensor(d["02"][k]).any()
    x = torch.randn(64, 8192, dtype=torch.bfloat16)
    v = torch.randn(8192, dtype=torch.float64)
    start = g.old.split(x, v)
    dest = g.old.split(x.flip(0), v)
    q = torch.tensor(g.alignment(start, dest, dest))
    assert torch.equal(q[..., 0], q[..., 1]) and torch.equal(q[..., 2], q[..., 1])


def test_frozen_rival_is_measured_separately_from_current_maximum(monkeypatch):
    monkeypatch.setattr(g.prior.yew, "pack", lambda x, first: [[] for _ in x])
    x = torch.zeros(2, 512, dtype=torch.bfloat16)
    x[:, 32] = 8
    x[:, 43] = 5
    pack = g.packer(None, "AC", x)
    x[:, 44] = 7
    assert pack(x) == [[43, 5, 44, 7, 0, 0]] * 2
