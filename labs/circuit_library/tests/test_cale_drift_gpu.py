"""Test input isolation and the two distinct restorations without any weights."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import drift_gpu as g


class Spy:
    def __init__(self):
        self.calls = []

    def forward(self, x, idx, w):
        self.calls.append((x.clone(), idx.clone(), w.clone()))
        return x + idx.max()


def test_count_replay_uses_only_target_features_and_sorted_peer_multiplicities():
    n = g.N
    model = Spy()
    x = torch.arange(8 * n, dtype=torch.float32)[:, None].repeat(1, 3)
    w = torch.full((8 * n, 2), 0.5)
    ix = torch.arange(8 * n * 2).view(8 * n, 2) % 7
    saved = (x.clone(), ix.clone(), w.clone())
    other = ix.clone()
    other[:n] = 200
    other[n:] = 1 + (other[n:] % 3)
    counts = g.histogram(other)
    out = g.replay(model, (x, ix, w), counts)
    assert torch.equal(out, x[:n] + 6) and len(model.calls) == 1
    xx, ii, ww = model.calls[0]
    for actual, original in zip((xx, ii, ww), saved, strict=True):
        assert torch.equal(actual[:n], original[:n])
    assert not xx[n:].any() and not ww[n:].any()
    assert torch.equal(ii[n:].flatten(), other[n:].flatten().sort().values)
    assert all(torch.equal(v, s) for v, s in zip((x, ix, w), saved, strict=True))
    g.replay(model, (x, ix, w), None)
    assert all(len(v) == n for v in model.calls[1])


def test_patch_undo_recomputes_target_and_removes_hook_even_after_failure(monkeypatch):
    ex = torch.nn.Identity()
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=ex))
    h = torch.zeros(8 * g.N, 2)

    def forward(_, b, h):
        return ex(h, h, h) + 7

    monkeypatch.setattr(g.st, "forward", forward)
    monkeypatch.setattr(ex, "forward", lambda x, i, w: x + 1)
    own = torch.ones_like(h[: g.N])
    alt = own * 3

    def run(mode):
        return g.t.execute(layer, {"h": h}, g.policy(mode, 0, ex, [], own, alt))[0]

    assert (run("zero")[: g.N] == 10).all()
    assert (run("zero")[g.N :] == 8).all()
    assert (run("undo") == 8).all()
    with pytest.raises(ValueError, match="patch shape"):
        g.t.execute(layer, {"h": h}, own[:1])
    assert not ex._forward_hooks and (ex(h, h, h) == 1).all()
    assert g.policy("later", 0, ex, [], own, alt) is None
    assert g.policy("zero", 1, ex, [], own, alt) is None


def test_reversal_recomputes_own_histogram_after_opposite_probe(monkeypatch):
    monkeypatch.setattr(g, "replay", lambda model, args, h: h)
    for layer in (0, 1, 39):
        assert g.policy("all", layer, None, [9, 4], 0, 1)(None) == [9]
        assert g.policy("back", layer, None, [9, 4], 0, 1)(None) == [9, 4]
        assert g.policy("alone", layer, None, [9, 4], 0, 1)(None) == [None]
        if layer > 0:
            assert g.policy("later", layer, None, [9, 4], 0, 1)(None) == [9]


def test_input_order_cannot_change_silently():
    x = torch.zeros(8 * g.N, 2)
    ix = torch.tensor([[1, 3]]).repeat(len(x), 1)
    w = torch.full_like(x, 0.5)
    assert not g.t.routed((x, ix, w), (x, ix, w)).any()
    with pytest.raises(ValueError, match="expert order"):
        g.t.routed((x, ix, w), (x, ix.flip(1), w))
