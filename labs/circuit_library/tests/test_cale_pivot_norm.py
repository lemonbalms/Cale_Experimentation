"""Compare analytic predictions with explicit states and the deployed module."""

from types import SimpleNamespace

import pytest

from experiments.cale import pivot_norm as p


def test_dose_study_has_separate_lists_and_both_contexts():
    study = p.Study()
    old = {frozenset(w) for a in p.PAST for w in a}
    words = {frozenset(w) for a in study.panels() for w in a}
    assert len(words) == 192 and words.isdisjoint(old)
    assert (
        len(p.I) == 32 and len(p.NAMES) == 18 and len(study.metadata(0)["words"]) == 128
    )
    assert all(p.I[name] == k for k, name in p.p.FIXED.items())


def test_adjoints_predict_a_direct_state_difference_with_nonzero_initial_state():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_norm_gpu as m

    torch.manual_seed(281251)
    q, k = torch.randn(2, 12, 3, 2, 8)
    g = -torch.rand(12, 3, 4)
    b = torch.rand_like(g)
    v = torch.randn(12, 3, 4, 6)
    dx = torch.randn_like(v)
    dx[:, -1] = 0
    start = torch.randn(12, 4, 8, 6)

    def replay(values):
        state = start
        for t in range(3):
            key = m.unit(k[:, t]).repeat_interleave(2, 1)
            decayed = state * g[:, t].exp()[..., None, None]
            residual = values[:, t] - torch.einsum("bhk,bhkv->bhv", key, decayed)
            state = decayed + torch.einsum(
                "bhk,bhv->bhkv", key, residual * b[:, t, :, None]
            )
        return torch.einsum(
            "bhk,bhkv->bhv", m.unit(q[:, -1]).repeat_interleave(2, 1), state
        ) / (8**0.5)

    expected = replay(v + dx) - replay(v)
    result, naive = m.predict(q, k, g, b, dx[:, :2])
    assert torch.allclose(result, expected, atol=5e-7)
    assert (naive - expected).norm() > 0.1


def test_doses_match_explicit_rank_one_writes_not_input_length():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_norm_gpu as m

    torch.manual_seed(1002)
    base, target, alt = torch.randn(3, 2, 2, 4, 6)
    k = torch.randn(2, 2, 2, 8)
    beta = torch.rand(2, 2, 4)
    values, stats = m.match(base, target, alt, k, beta)
    assert stats.shape == (2, 2, 6)

    def operator(v):
        return torch.einsum(
            "bshk,bshv->bshkv",
            m.unit(k).repeat_interleave(2, 2),
            beta[..., None] * (v - base),
        ).flatten(2)

    a, moved, rotated = map(operator, values)
    assert torch.allclose(a.norm(dim=-1), stats[..., 0])
    assert torch.allclose(a.norm(dim=-1), moved.norm(dim=-1))
    assert torch.allclose(a.norm(dim=-1), rotated.norm(dim=-1))
    assert ((a * rotated).sum(-1).abs() < 1e-5).all()
    assert not torch.allclose((values[0] - base).norm(), (values[1] - base).norm())


def test_real_chunk_operator_recovery_and_mechanism():
    torch = pytest.importorskip("torch")
    mod = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from experiments.cale import pivot_norm_gpu as m

    cfg = SimpleNamespace(
        hidden_size=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        output_gate_type=None,
        layer_types=["linear_attention"] * 40,
    )
    torch.manual_seed(673)
    with torch.inference_mode():
        op = mod.Qwen4MoeTextGatedDeltaNet(cfg, 32).eval()
        x = torch.randn(64, 63, 64)
        z = m.pack(x)
        for rows, ref in m.GROUPS:
            z[rows] = z[ref].clone()
        raw = m.pack(op(x))
        changed, undo, geom, err = m.run_pair(op, (x,), {})
        assert tuple(geom.shape) == (2, 2, 2, 6)
        assert tuple(err.shape) == (6, 2, 3)
        assert raw.equal(undo)
        assert changed[m.RESTORE].equal(changed[m.I["native.both.actual"]])
        assert (err[..., 0] > 0).all()
        assert (err[..., 1] < 1e-7 * err[..., 0]).all()
        assert changed[list(p.p.FIXED)].equal(raw[list(p.p.FIXED)])
        assert (geom[..., [2, 4]] - 1).abs().max() < 1e-5
        assert geom[..., 5].abs().max() < 1e-5
        assert all(not changed[i, :, -1].equal(raw[i, :, -1]) for i in m.ACTUAL)
