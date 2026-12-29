from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import pivot_message as p


def test_single_calibration_crosses_both_panels_without_shared_letters():
    earlier = {frozenset(w) for g in p.PRIOR for w in g}
    fresh = {frozenset(w) for g in p.panels() for w in g}
    assert len(earlier) == 1944 and len(fresh) == 192 and not fresh & earlier
    assert all(w.isdisjoint(p.CALIBRATE) for w in fresh)
    assert len(p.metadata(0)["words"]) == 128 and len(p.I) == 32
    x = {k: {m: np.zeros((96, 2)) for m in p.timing.METRICS.values()} for k in p.ARMS}
    x["clean.one"]["other"][:, 1] = 1
    x["clean.rev1"]["other"][:16, 1] = 1
    terms = p.terms({"A": x, "B": x})
    assert len(terms) == 128 and terms["A.clean.one.control.1.wins"][0].sum() == 80
    assert not terms["A.clean.two.control.1.wins"][0].any()


def test_projection_split_and_sign_do_not_consume_recipient_target(tmp_path):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_message_gpu as g

    delta = torch.zeros(2, 7, 128, dtype=torch.double)
    delta[0, :, 1] = 2
    delta[1, :, 1] = -2
    path = tmp_path / "one.safetensors"
    a = g.freeze(path, delta)
    assert a["bytes"] == path.stat().st_size and a["axis"].shape == (7, 128)
    with pytest.raises(ValueError, match="calibration"):
        g.freeze(path, delta)
    delta[:, :, 10] = 3
    z, m = g.changes(torch.zeros_like(delta), delta, a["axis"])
    assert z[0].equal(z[3]) and (z[1] * z[2]).sum() == 0
    assert (z[1][:, :, 10] == 0).all() and (z[2][:, :, 1] == 0).all()
    assert m[:, 2].tolist() == [1, 1] and z[4].equal(z[16])
    assert all(
        z[j].equal(g.changes(delta * 2, delta * 3, a["axis"])[0][j])
        for j in (4, 5, 9, 10, 14, 15, 16, 20)
    )


def test_projection_hook_removes_all_recipient_donors_from_fixed_edits(
    tmp_path, monkeypatch
):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_message_gpu as g

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_proj = torch.nn.Linear(512, 4, bias=False)
            with torch.no_grad():
                self.out_proj.weight.zero_()
                self.out_proj.weight[0, 400] = 1

        def forward(self, x):
            return self.out_proj(x.cumsum(1))

    layer = Layer()
    monkeypatch.setattr(g.st, "forward", lambda _, b, x: layer(x))
    bank = {}
    checks = []
    for n in (1, 3, 5):
        h = torch.zeros(64, 26, 512)
        h[1::2, :, 400] = n
        for i in range(15, 24):
            h = g.boundary(h, 8, i)
        out = g.step(
            SimpleNamespace(linear_attn=layer),
            {},
            h,
            8,
            bank,
            tmp_path / "test.safetensors",
            checks,
            n == 1,
        )
        y = g.engine.pack(g.boundary(out, 8, 24))
        assert y[8].equal(y[11]) and y[12, :, :19].equal(y[5, :, :19])
        assert (y[8, 0, 19:, 0] - y[5, 0, 19:, 0] == 8 * n).all()
        for ref, k in ((0, 24), (5, 12)):
            assert (y[k, 0, 19:, 0] - y[ref, 0, 19:, 0] == 8).all()
            assert (y[k, 1, 19:, 0] - y[ref, 1, 19:, 0] == -8).all()
    assert (
        len(checks) == 2
        and not layer._forward_hooks
        and not layer.out_proj._forward_pre_hooks
    )
