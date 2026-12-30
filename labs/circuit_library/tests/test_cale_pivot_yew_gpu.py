"""Verify full-vocabulary and component counterfactuals independent of inference."""

import pytest


def test_new_leader_can_be_outside_the_top_two_of_both_inputs():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_yew_gpu as g

    a = torch.tensor([[10, 9, 0, 0, 8]], dtype=torch.bfloat16)
    b = torch.tensor([[0, 0, 10, 9, 8]], dtype=torch.bfloat16)
    total = g.additive(torch.ones_like(a), a, b)
    assert total.dtype == torch.float32
    assert total.tolist() == [[9, 8, 9, 8, 15]]
    assert total.argmax().item() == 4


def test_signed_fixed_step_has_no_donor_dependency():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_yew_gpu as g

    x = torch.tensor([[0, 5], [3, 1]], dtype=torch.bfloat16)
    u = torch.tensor([1.0, 0.0], dtype=torch.float64)
    z, rec = g.moved(x, u, g.fixed(torch.tensor([34, 32])))
    assert z.tolist() == [[36, 5], [-33, 1]]
    assert rec == [[36, 0, 36], [-36, 0, -36]]
    with pytest.raises(ValueError):
        g.fixed(torch.tensor([33, 35]))


def test_mixer_pins_change_only_named_factors():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_yew_gpu as g

    def block(v, r, k):
        return (
            torch.full((2, 1, 4, 1), v),
            torch.full((2, 1, 4, 1), r),
            torch.full((2, 1, 4), k),
        )

    host = block(1.0, 2.0, 3.0)
    x = host[0].reshape(2, -1)
    params = (torch.zeros(4), torch.ones(2, 4), torch.ones(4, 2))

    def mixer(h):
        return g.mix.blend(*g.mix.parts(h[:, 0], params), params[0])[:, None]

    z = g.readouts(x, params, host, mixer)
    parts = g.mix.parts(x, params)
    assert torch.equal(z["native"], mixer(x[:, None])[:, 0])
    assert torch.equal(z["frozen"], torch.full_like(z["frozen"], 6))
    assert torch.equal(z["rms"], g.mix.blend(parts[0], parts[1], host[2], params[0]))
    assert torch.equal(z["gate"], g.mix.blend(parts[0], host[1], parts[2], params[0]))
