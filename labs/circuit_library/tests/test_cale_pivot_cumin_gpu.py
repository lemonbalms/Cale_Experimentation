"""Restore actual BF16 output columns and compare final crossings with explicit controls."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_cumin_gpu as g


def test_midpoint_and_signed_half_difference_reconstruct_change():
    d = torch.tensor([3.0, -1.0, 0.0, 4.0], dtype=torch.float64)
    v = g.components(d)
    assert v["common"].tolist() == [1, 1, 2, 2]
    assert v["split"].tolist() == [2, -2, -2, 2]
    assert torch.equal(v["common"] + v["split"], v["both"])


def test_bisection_strictly_reduces_rounding_error_without_touching_other_streams():
    torch.manual_seed(560)
    x = torch.randn(64, 8192, dtype=torch.bfloat16)
    u = g.g.prior.g.axis(torch.randn(8192, dtype=torch.float64))
    d = torch.linspace(-0.4, 0.4, 64, dtype=torch.float64)
    z, r = g.clamp(x, u, d)
    assert torch.allclose((z.double() - x.double()) @ u, r[:, 1])
    assert torch.linalg.norm(r[:, 1] - d) < torch.linalg.norm(r[:, 2])
    assert torch.linalg.norm(r[:, 1] - d) < 0.02 * torch.linalg.norm(d)
    assert g.clamp(x, u, d * 0)[0].equal(x)


def test_outer_sigmoid_is_separate_from_final_gain():
    z = torch.tensor([[12.0]])
    host = {"z": z, "mlp_gain": z / 4, "routed": z / 3}
    assert g.mix(host, z, {"gate": z * 0}).item() == 42.0
    assert g.mix(host, z, {"gate": z * 100}).item() == 60.0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_exact_full_batch_replay_and_crossed_cells_on_projection(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs GPU")
    torch.manual_seed(561)
    proj = torch.nn.Linear(512, 2048, bias=False, dtype=torch.bfloat16, device=device)
    w = proj.weight.clone()
    _, restore = g.save_channels(proj, tmp_path, 0)

    def rand(n):
        return torch.randn(64, n, device=device, dtype=w.dtype)

    records = {}
    for j in (0, 1):
        full = rand(64 * 512).reshape(4096, 512)
        a = {
            "mid": full[63::64].contiguous(),
            "shared": proj(full)[63::64].clone(),
            "z": rand(8192),
            "gate": rand(1),
            "routed": rand(2048),
            "mlp_gain": rand(4),
        }
        a["final"] = g.mix(a, a["shared"], a)
        records[j] = a
    g.zero_columns(proj, restore, records)
    assert w.equal(proj.weight)
    a, b = records.values()
    rows = g.cube(proj, a, b)
    assert set(rows) == (set(g.p.CUBE) | set(g.p.EXTRA)) - {"fixed"}
    assert rows["010"].equal(g.mix(a, b["shared"], a))
    assert rows["101"].equal(g.mix(b, a["shared"], b))
    for j in (116, 129):
        z = a["mid"].clone()
        z[:, j] = 0
        assert g.project(proj, z).equal(a[j])
        z[:, j] = b["mid"][:, j]
        assert g.mix(b, g.project(proj, z), b).equal(rows[str(j) + "one"])
    with pytest.raises(ValueError):
        g.save_channels(proj, tmp_path, 0)
