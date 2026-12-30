"""Reproject in the native row layout and verify group membership."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_sumac_gpu as g


def test_endpoints_have_disjoint_masks():
    a, b = g.masks("cpu")
    assert (a ^ b).all() and a.sum() == 32 and a[::2].all()


def test_gate_and_up_are_recomputed_independently():
    torch.manual_seed(569)
    h = torch.nn.Module()
    h.gate_proj = torch.nn.Linear(16, 8, bias=False)
    h.up_proj = torch.nn.Linear(16, 8, bias=False)
    h.act_fn = torch.nn.SiLU()
    x = torch.randn(64, 16)
    a, u, v = g.factors(h, x)
    assert torch.allclose(h.act_fn(h.gate_proj(x)), a)
    assert torch.allclose(h.up_proj(x), u) and v.equal(a * u)
