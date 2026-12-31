"""Check actual paired projection hooks with a small CPU attention and known sums."""

import pytest

torch = pytest.importorskip("torch")

from experiments.cale import pivot_strait_gpu as gpu

p = gpu.p


def test_local_axis_uses_new_cohort_and_checks_every_token(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(p, "words", lambda i: [("ABCDEZ", "ZBCDEA")] * 96)
    monkeypatch.setattr(p, "rival", lambda i: [("Z", "A")] * 96)
    monkeypatch.setattr(p.last, "words", lambda i: [("BBCDEZ", "ZBCDEB")] * 96)
    x = torch.zeros(64, 64, dtype=torch.long)
    x[:, 40:56:3] = torch.tensor(
        [[ord(c) - 33 for c in w] for w in ("ABCDEZ", "ZBCDEA")] * 32
    )
    head = SimpleNamespace(weight=torch.arange(100).reshape(100, 1))
    t = {"b": [{"x": x}], "n": 0}
    assert gpu.readout_axis(t, 2, head).flatten().tolist() == [-25, 25] * 32
    x[0, 40] += 1
    with pytest.raises(ValueError, match="letter order"):
        gpu.readout_axis(t, 2, head)


def test_all_positions_and_complements_restore_original():
    x = torch.arange(64 * 3).view(1, 64, 3)
    y = x + 400
    for name, ix in p.SUBSETS.items():
        z = gpu.splice(x, y, name)
        assert (z[:, ix] == y[:, ix]).all()
        assert torch.equal(z, gpu.splice(y, x, "no_" + name))
        assert torch.equal(gpu.splice(z, x, name), x)
        assert ((z - x) != 0).sum() == len(ix) * 3
    with pytest.raises(ValueError, match="token layout"):
        gpu.splice(x[:, :63], y, "all")


def test_each_counterfactual_matches_known_gate_and_site_effects(monkeypatch):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for k in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                setattr(self, k, torch.nn.Identity())

        def forward(self, x, k, v):
            q, g = self.q_proj(x).unflatten(-1, (16, 2, 256)).unbind(-2)
            z = (
                q[:, -1]
                + self.k_proj(k).sum(1)[:, None, :]
                + self.v_proj(v).sum(1)[:, None, :]
            )
            return self.o_proj((z * g[:, -1].sigmoid()).flatten(1))

    def inputs(bit):
        x = torch.zeros((2, 64, 8192))
        x[:, -1].unflatten(1, (16, 2, 256))[:, :, 0] = bit * 10.0
        x[:, -1].unflatten(1, (16, 2, 256))[:, :, 1] = bit * 2.0
        k = bit * torch.arange(1, 65).view(1, 64, 1).expand(2, -1, 256).float()
        v = bit * torch.ones_like(k) * 32.0
        return {"args": (x, k, v), "kwargs": {}, "q": x[:, -1], "k": k, "v": v}

    monkeypatch.setattr(gpu.base.prev, "last", lambda x: x)
    toy = Toy()
    left, right = inputs(0), inputs(1)
    records = gpu.observe(toy, left, right)
    for (q, g, k, v), (before, after) in records.items():
        total = q * 10 + sum(i + 1 for i in p.SITES[k]) + 32 * len(p.SITES[v])
        assert before.eq(total).all()
        assert torch.allclose(
            after, torch.full_like(after, total) * torch.tensor(g * 2.0).sigmoid()
        )
    assert toy(*left["args"]).eq(0).all()
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in toy.modules())
    assert not gpu.gate(left["q"]).any()


def test_head_specific_local_gap_and_batch_projection(monkeypatch):
    from types import SimpleNamespace

    head = torch.zeros((2, 4096))
    paired = head.clone()
    paired[:, 6 * 256 : 7 * 256] = 2
    paired[:, 7 * 256 : 8 * 256] = 3
    w = torch.ones((1, 4096))
    labels = torch.tensor([[1.0], [-1.0]])
    records = {x: (2 * paired, paired) for x in p.CORNERS}
    records[p.CORNERS[0]] = (head, head)

    def single(w, *xs):
        assert len(xs) <= 64
        return torch.stack(xs) @ w.T

    monkeypatch.setattr(gpu.base, "project", single)
    att = SimpleNamespace(o_proj=SimpleNamespace(weight=w))
    result, local = gpu.outputs(att, records, head, paired, labels)
    assert tuple(result) == p.NAMES
    for h, z in ((7, 768), (6, 512)):
        assert result[p.arm(h, 1, 1, "all", "all")].eq(z).all()
        assert local[str(h)][0][-1] == [2 * z, -2 * z]
        assert local[str(h)][1][-1] == [z, -z]
    with pytest.raises(ValueError, match="natural corners"):
        gpu.outputs(att, records, paired, head, labels)
