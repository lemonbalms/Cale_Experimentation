"""Check paired rotations, deletion, replay and failure paths on synthetic data."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_fennel_replay as r


def test_both_directions_match_norm_and_cancel_in_exact_arithmetic():
    x = torch.zeros((4, 128))
    y = torch.arange(512).float().reshape(4, -1)
    order = y.argsort(dim=1, descending=True)
    original, a, b = r.perturb(x, y, order)
    assert original.equal(y) and a.equal(-b)
    assert torch.all((a * y).sum(1) == 0)
    assert (a * a).sum(1).equal((y * y).sum(1))
    other = r.perturb(x, y + 2, order)[1]
    assert ((other - a) ** 2).sum() == 4 * y.numel()


def test_exception_restores_all_columns(tmp_path, monkeypatch):
    groups = [list(range(j, j + 32)) for j in [0, 32, 64]]
    layer = torch.nn.Linear(512, 16, bias=False, dtype=torch.bfloat16).requires_grad_(
        False
    )
    w = layer.weight.detach().clone()
    h, undo = r.archive(layer, tmp_path, 1, groups)
    assert len(h) == 64

    def fail(*args):
        assert not layer.weight[:, [5, 7]].any() and layer.weight[:, 6].equal(w[:, 6])
        raise ValueError("intentional")

    monkeypatch.setattr(r.old, "project", fail)
    with pytest.raises(ValueError, match="intentional"):
        r.erase(layer, {"ref": {"mid": None}}, [5, 7], undo)
    assert layer.weight.equal(w)
    with pytest.raises(ValueError, match="unique new archive"):
        r.archive(layer, tmp_path, 1, groups)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_projected_columns_can_be_removed_and_reloaded(tmp_path):
    groups = [list(range(j, j + 32)) for j in [0, 32, 64]]
    layer = torch.nn.Linear(
        512, 2048, bias=False, dtype=torch.bfloat16, device="cuda"
    ).requires_grad_(False)
    _, restore = r.archive(layer, tmp_path, 2, groups)
    mid = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16)
    v = r.old.project(layer, mid)
    masked = mid.clone()
    masked[:, :8] = 0
    z = r.erase(layer, {"ref": {"mid": mid}}, groups[0][:8], restore)
    assert z["ref"].equal(r.old.project(layer, masked))
    assert not v.equal(z["ref"]) and v.equal(r.old.project(layer, mid))
