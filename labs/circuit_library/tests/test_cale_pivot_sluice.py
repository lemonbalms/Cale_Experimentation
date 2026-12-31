"""Check the disjoint donor split and live pre-projection interventions."""

import json
from types import SimpleNamespace

import pytest

from experiments.cale import pivot_sluice as p


def test_plan_donors_and_stems():
    def words(part):
        return {
            frozenset(word)
            for i in (0, 8, 12, 20)
            for pair in part.words(i)
            for word in pair
        }

    new = words(p.Panel(0))
    # Both placements swap the same two endpoints. Equal-end panels are excluded.
    assert len(new) == 384 and new.isdisjoint(words(p.prev.Panel(0)))
    assert (
        len(
            {
                word
                for i in (0, 8, 12, 20)
                for pair in p.Panel(0).words(i)
                for word in pair
            }
        )
        == 768
    )
    assert len(p.ARMS) == len(set(p.ARMS)) == 87
    assert p.spec() == json.loads((p.ROOT / "pivot-sluice-inputs.json").read_bytes())
    for j, (ctx, n) in enumerate(p.ROWS):
        alt, m = p.ROWS[p.donor(j)]
        assert ctx != alt and n // 12 != m // 12 and n % 2 != m % 2
        assert n // 4 % 3 != m // 4 % 3 and n // 2 % 2 == m // 2 % 2
        assert p.donor(p.donor(j)) == j


def test_direction_and_norm_control():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_sluice_gpu as g

    d = torch.arange(512, dtype=torch.double).reshape(2, 256)
    a = g.geometry(d, torch.eye(256)[:3])
    assert torch.allclose(a["axis"] + a["rest"], d)
    assert torch.allclose(a["roll"].norm(dim=1), a["axis"].norm(dim=1))
    assert torch.allclose(a["axis"], -a["reverse"])
    assert (a["axis"][:, 3:] == 0).all()
    with pytest.raises(ValueError, match="direction"):
        g.geometry(d, torch.zeros_like(d))


def test_cpu_calibration_rows_for_cuda_recipients():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA recipient")
    from experiments.cale import pivot_sluice_gpu as g

    x = torch.arange(64 * 256, dtype=torch.double).reshape(64, 256)
    donor = x.flip(1).contiguous()
    expected = g.geometry(x, donor)
    got = g.geometry(x.cuda(), donor)
    assert set(got) == set(p.CROSS)
    for k, v in got.items():
        assert v.is_cuda and torch.allclose(v.cpu(), expected[k], atol=1e-9)


def test_only_requested_rows_and_locations_change():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_sluice_gpu as g

    base = {
        "q": torch.zeros(1, 512),
        "k": torch.zeros(1, 3, 512),
        "v": torch.zeros(1, 3, 512),
    }
    src = {k: torch.ones_like(v) for k, v in base.items()}
    for k in base:
        z = torch.zeros(1, 64, 8192 if k == "q" else 512)
        for m in range(32):
            y = g.hybrid(k, z, base, src, m)
            expected = torch.zeros_like(z)
            if k == "q":
                if m & 1:
                    expected[:, 60, 3584:3840] = 1
                if m & 2:
                    expected[:, 60, 3840:4096] = 1
            else:
                if m & (4 if k == "k" else 8):
                    expected[:, 58] = 1
                if m & 16:
                    expected[:, 59:61] = 1
            assert y.equal(expected) and not z.any()


def test_restore_query_after_exception(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_sluice_gpu as g

    w = torch.ones(8192, 2)
    layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=SimpleNamespace(weight=w)))

    def crash(*args):
        assert not w[3584:3840].any() and (w == 0).sum() == 512
        raise RuntimeError("simulated")

    monkeypatch.setattr(g.st, "forward", crash)
    with pytest.raises(RuntimeError, match="simulated"):
        next(g.weight_runs(layer, None, None, None, w.clone()))
    assert w.eq(1).all()


def test_87_arms_no_leaks_and_live_suffix(monkeypatch):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_sluice_gpu as g

    torch.set_num_threads(1)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda v: v)

    class Q(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.ones(8192, 1)

        def forward(self, x):
            return x * self.weight.T

    class Att(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = Q()
            self.k_proj = torch.nn.Identity()
            self.v_proj = torch.nn.Identity()
            self.o_proj = torch.nn.Identity()

        def forward(self, x):
            q = self.q_proj(x)
            k = self.k_proj(x.expand(-1, -1, 512))
            v = self.v_proj((x * 2).expand(-1, -1, 512))
            signal = (
                q[:, :, 3584:3840]
                + q[:, :, 3840:4096]
                + (k + v).cumsum(1)[:, :, :256] * 0.01
            )
            a = self.o_proj(signal.repeat(1, 1, 16))
            return (a[:, :, 1792:1793],)

    att = Att()
    layer = SimpleNamespace(layer_type="indexed_attention", self_attn=att)
    calls = []

    def forward(layer, b, x):
        calls.append(1)
        return x + (layer.self_attn(x)[0] if i == 35 else x.cumsum(1) * 0.01)

    monkeypatch.setattr(g.st, "forward", forward)
    monkeypatch.setattr(
        g.capture, "labels", lambda *args: torch.tensor([[3, 2, 1]] * 64)
    )
    monkeypatch.setattr(g.capture.old, "raw", lambda lm, head, v: v * torch.arange(8))
    rows = []
    for j in (0, 2):
        x = torch.ones(64, 64, 1)
        x[:, 18:] += j * 0.125
        rows.append(
            {"n": j, "states": {"clean": x}, "roll": x.roll(17, 0), "b": ({}, {})}
        )
    w = att.q_proj.weight.clone()
    with torch.inference_mode():
        for i in range(34, 40):
            calls.clear()
            if i == 35:
                g.calibrate(layer, rows)
            g.evolve(
                layer, None, None, i, rows, 0, w, {p.donor(t["n"]): t for t in rows}
            )
            assert len(calls) == 2 * p.CALLS[i] // len(p.ROWS)
            assert att.q_proj.weight.equal(w)
            if i == 35:
                for t in rows:
                    assert t["paths"]["tip"].equal(t["paths"]["mix31"])
                    assert not t["paths"]["tip"].equal(t["paths"]["mix0"])
                    assert not any(t["audit"]["errors"][-1])
    assert all(len(t["out"]["scores"]) == 87 for t in rows)
