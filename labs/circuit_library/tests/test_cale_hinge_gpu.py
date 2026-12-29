"""Small tensor checks for conditional copying. No checkpoint or CUDA required."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import hinge_edit as e
from experiments.cale import hinge_gpu as gpu


def test_routed_hook_preserves_seven_peers_and_bypasses_itself():
    class Routed(torch.nn.Module):
        def forward(self, x, idx, w):
            return x + len(idx) + w

    ex = Routed()
    h = ex.register_forward_hook(gpu.isolate)
    x = torch.zeros(752, 2)
    y = ex(x, x, x)
    h.remove()
    assert torch.all(y[:94] == 94) and torch.all(y[94:] == 752)
    assert torch.all(ex(x, x, x) == 752)


@pytest.mark.parametrize("mode", e.p.MODES)
def test_only_the_recipient_changes_and_undo_is_exact(mode):
    n = 1 if mode == "solo" else 8
    gen = torch.Generator().manual_seed(6634)
    states = {
        str(k): torch.randint(-4, 5, (n, 94, 72), generator=gen).bfloat16()
        for k in e.p.ROWS
    }
    meta = {k: k for k in states}
    log = {}
    e.expand(states, mode, 23, log)
    x = states["0"].clone()
    pos = e.p.L + e.p.U
    x[0, pos] = states["1"][0, pos]
    assert torch.equal(states["lu"], x)
    for k, h in states.items():
        source = gpu.context(meta, k)
        assert torch.equal(h[1:], states[source][1:])
    if mode != "batch":
        assert (
            gpu.context(meta, "reverse.lu") == "1"
            and gpu.context(meta, "second.lv") == "4"
        )
        assert torch.equal(states["suffix"][0, -40:], states["1"][0, -40:])
        assert torch.equal(states["neutral"][0, -40:], states["2"][0, -40:])
    # Simulate distinct changes both downstream and in peer states at the next layer.
    states["lu"][:, -1] += 7
    states["lu"][1:] += 10
    e.expand(states, mode, 24, log)
    for arm, ref in (("block", "lu"), ("keep", "l")):
        assert torch.equal(states["u." + arm][1:], states[ref][1:])
        assert torch.equal(states["u." + arm][0, -1], states[ref][0, -1])
    assert log["outside24"] == [0, 1] and not log["only_u"]
    assert torch.equal(states["u.keep"][0, -39], states["lu"][0, -39])
    assert torch.equal(states["u.block"][0, -39], states["l"][0, -39])
    if mode != "batch":
        assert torch.equal(states["u.rescue"], states["lu"])
        assert torch.equal(states["u.revert"], states["l"])
        for key in ("edit", "block", "keep"):
            assert log[key]["error"] <= 1e-9
