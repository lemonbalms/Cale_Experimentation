"""Check intervention semantics on tensors, including the GPU reload path."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import pivot_clove_gpu as g


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_restore_three_36_blocks_byte_for_byte(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    w = torch.randn(2048, 4096, dtype=torch.bfloat16, device=device)
    clean = w.clone()
    params, restore = g.save36(tmp_path, 0, w)
    for k in ("21", "22", "23"):
        slab = w[:, g.m.columns(int(k))]
        assert params[k].device == w.device and params[k].equal(slab)
        slab.zero_()
        assert params[k].any()
    restore()
    assert w.equal(clean)
    with pytest.raises(ValueError):
        g.save36(tmp_path, 0, w)


def test_freeze_one_write_uses_updated_recipient_and_other_writes():
    def point(z, r, s, a):
        multiply = lambda k: torch.tensor([[float(k)]])
        return {
            "routed": multiply(r),
            "shared": multiply(s * 2),
            "gate": multiply(0),
            "mlp_gain": multiply(a),
            "mlp": multiply(r + s),
            "z": multiply(z),
            "write": multiply(a * (r + s)),
        }

    out = g.holds(point(10, 3, 7, 4), point(20, 5, 11, 2))
    assert {k: v.item() for k, v in out.items()} == {
        "preMLP": 60,
        "fixedRouted": 48,
        "fixedShared": 44,
        "fixedGain": 84,
    }


def test_reset_changes_only_one_final_projection_before_rounding():
    a = torch.randn(8, 8192, dtype=torch.float64)
    b = torch.randn_like(a)
    u = g.g.prior.g.axis(torch.randn(8192, dtype=a.dtype))
    fixed, err = g.reset(a, b, u)
    assert err[:, 1].abs().max() < 1e-10
    assert torch.allclose(fixed - b, err[:, 0, None] * u)
    assert fixed[:, 6144:].equal(b[:, 6144:])
    assert g.reset(a, a, u)[0].equal(a)


def test_targets_record_signed_dot_not_norm_loss():
    x = torch.tensor([[1.0, 2.0], [-1.0, -2.0]])
    assert g.movement(x, -x).tolist() == [[5, -10, 20]]


def test_archive_mismatch_detects_rounding_even_if_original_is_full_rank():
    from experiments.cale.pivot_clove_archive import mismatch

    a = torch.eye(2)
    b = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    assert mismatch(a, b, a - b)["different"] == 0
    d = mismatch(a, b, 0.75 * (a - b))
    assert d["different"] == 1 and d["largest_entry"] == 0.25
    assert d["relative_to_component"] == 0.25 and d["cosine"] == 0
