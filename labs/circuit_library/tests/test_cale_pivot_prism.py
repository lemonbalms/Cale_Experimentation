import pytest

from experiments.cale import pivot_prism as p


def test_choice_uses_both_panels_and_both_prompts():
    a = [[0.1] * 4 for _ in range(32)]
    a[1] = [0.9, 0.9, 0.9, 0.19]
    a[2] = a[4] = [0.2] * 4
    assert p.choose(a) == 2
    with pytest.raises(ValueError):
        p.choose(a[1:])


def test_swap_is_local_and_joint_reduces_to_paired_values():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_prism_gpu as g

    x = t.randn(64, 64, 4096, dtype=t.bfloat16)
    assert g.patch(x, "undo").equal(x)
    peer = t.arange(64) ^ 1
    assert g.patch(x, "all")[:, -1].equal(x[peer, -1])
    for i in (0, 1, 18, 31):
        z = g.patch(x, f"h{i}")
        assert z[:, :-1].equal(x[:, :-1])
        assert z[:, -1, i * 128 : i * 128 + 128].equal(
            x[peer, -1, i * 128 : i * 128 + 128]
        )
        assert g.patch(z, f"h{i}").equal(x)
    ref = t.randn(64, 3, dtype=t.bfloat16)
    a = t.tensor(g.measures(ref, ref[peer]))
    assert (a[:, :, 0] == a[:, :, 1]).all() and (a[:, :, 0] == a[:, :, 2]).all()


def test_gate_moments_replay_float32_arithmetic_exactly():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_prism_gpu as g

    x = t.tensor([[0.013], [1.75]] * 32, dtype=t.bfloat16)
    z = x.neg()
    d = x[t.arange(64) ^ 1].float() - x.float()
    e = z.float() - x.float()
    assert g.measures(x, z) == t.stack([d.square(), d * e, e.square()], -1).tolist()
