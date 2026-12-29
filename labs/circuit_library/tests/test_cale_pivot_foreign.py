import pytest

from experiments.cale import pivot_foreign as p


def test_frozen_recipient_donor_sets_and_swaps():
    p.selection()
    assert (
        p.frozen()["plan"]
        == "2963f375c9b8cf4da29f6d561865f380377f348d5e33fb9807b14c639d446a1b"
    )
    prior = {frozenset(w) for group in p.PAST for w in group}
    assert len(prior) == 5784 and len(p.ARMS) == len(p.I) == 16
    for block in p.panels():
        assert len(block) == 96
        for a, b in block:
            assert set(a).isdisjoint(b)
            for w in (a, b):
                assert len(set(w)) == 4 and frozenset(w) not in prior
                prior.add(frozenset(w))
    assert len(prior) == 6168


def test_exchange_redirects_only_the_destination():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_foreign_gpu as g

    src = torch.arange(2 * 64).reshape(2, 64)
    assert g.expand(src, 3).tolist() == [[6, 7, 70, 71][i % 4] for i in range(64)]
    src = torch.arange(1, 5, dtype=torch.float32).reshape(2, 2, 1)
    z = g.sources(src)
    assert z["foreign"].flatten().tolist() == [4, 3, 2, 1]
    assert z["same"].flatten().tolist() == [3, 4, 1, 2]
    assert z["within"].flatten().tolist() == [2, 1, 4, 3]
    assert torch.equal(z["delta"] + z["negative"], src * 2)
    torch.manual_seed(302)
    y = torch.randn(4, 10, 9).repeat(16, 1, 1)

    def conv(k, w):
        return w + k * w.roll(1, -1) + 0.25 * w.roll(2, -1)

    kernels = {"restore": 1.0, "lag1": 0.0}
    out, checks, controls = g.intervene(1.0, kernels, 2, y, conv)
    base = conv(1.0, y)
    assert checks.shape == (6, 2, 2) and checks.min() > 0
    assert controls.shape == (4, 2, 2, 2, 4)
    assert torch.allclose(
        controls[..., 2], torch.ones_like(controls[..., 2]), atol=1e-5
    )
    assert torch.equal(out[:, :2], base[:, :2])
    assert torch.equal(out[:, :, :-2], base[:, :, :-2])
    for k, j in (
        ("foreign", [3, 2, 1, 0]),
        ("same", [2, 3, 0, 1]),
        ("within", [1, 0, 3, 2]),
    ):
        expected = y[:4].clone()
        expected[:, 2:, -3] = y[j, 2:, -3]
        assert torch.equal(
            g.pack(out)[p.I[k + ".swap"]].flatten(0, 1)[:, :, -2],
            conv(1, expected)[:, :, -2],
        )
    g.validate(out.transpose(1, 2))
    with pytest.raises(ValueError, match="lag deletion"):
        g.intervene(1.0, kernels | {"lag1": 1.0}, 2, y, conv)
