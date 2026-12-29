from types import SimpleNamespace

import numpy as np
import pytest

from experiments.cale import pivot_block as p


def test_actual_archive_and_new_sets():
    prior = p.prev.PRECEDING + p.prev.panels()
    assert len({frozenset(w) for items in prior + p.panels() for w in items}) == 1752
    assert len(p.metadata(2)["words"]) == 128 and len(p.I) == 32
    z = p.projection()
    assert z["screen"] == p.lab_plan.digest(
        p.preflight.read(p.ROOT / "pivot-headscan.json")
    )
    assert len(z["heads"]) == 32
    for j, h in enumerate(z["heads"]):
        assert h["columns"] == [j * 128, (j + 1) * 128]
        assert 0 < h["removed_nonzero"] <= 262144
        assert 0 < h["min_gain"] <= h["max_gain"] < h["frobenius"]
        assert h["max_probe_residual"] < 1e-12
    assert len({h["ablated_sha256"] for h in z["heads"]}) == 32


def test_active_specificity_subtracts_unedited_task_damage():
    data = {
        k: {f: np.zeros((96, 2)) for f in ("native", "other", "target_gap", "gap")}
        for k in p.ARMS
    }
    data["post27"]["other"][:, 1] = 1
    data["clean"]["native"][:32, 1] = 1
    out = p.terms({"A": data, "B": data})
    assert len(out) == 128 and out["A.active.specific.1.wins"][0].sum() == 64
    assert out["B.native.drop.1.wins"][0].sum() == 32


def test_exact_rotations_and_zero_difference():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_block_gpu as g

    x = torch.arange(48).view(8, 6).double()
    a, b = p.bank.controls(x)
    assert torch.equal(a.T @ a, x.T @ x) and torch.equal(a, -b)
    base = x.view(2, 4, 6)
    changes, s = g.rotated(base, base * 2)
    assert len(changes) == 3 and (s[:, :, 1] == 1).all() and (s[:, :, 2] == 0).all()
    assert (g.rotated(base, base)[1] == 0).all()


def test_recovered_arms_and_same_site_delta(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_block_gpu as g

    class Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_proj = torch.nn.Linear(512, 8, bias=False)
            with torch.no_grad():
                self.out_proj.weight.zero_()
                self.out_proj.weight[:, 400] = 1

        def forward(self, x):
            return self.out_proj(x.cumsum(1))

    target = Module()
    monkeypatch.setattr(g.st, "forward", lambda layer, b, h: target(h))
    w = target.out_proj.weight.detach()
    weights = {tag: w.clone() for tag in p.WEIGHTS}
    weights["zero"][:] = 0
    h = torch.zeros(64, 26, 512)
    h[1::2, :, :] = 1
    for i in range(15, 24):
        h = g.boundary(h, 8, i)
    checks = []
    y = g.intervene(SimpleNamespace(linear_attn=target), {}, h, 8, weights, checks)
    y = g.engine.pack(g.boundary(y, 8, 24))
    assert (y[8] == 0).all() and y[9].equal(y[0])
    assert y[26, :, :19].equal(y[5, :, :19])
    assert not y[26, :, 19:].equal(y[5, :, 19:])
    assert np.asarray(checks).shape == (1, 2, 2, 2, 3)
    assert not target._forward_hooks and not target.out_proj._forward_pre_hooks
