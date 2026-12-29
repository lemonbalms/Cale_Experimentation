"""Small exact counterfactuals for the new path design, using CPU tensors."""

import pytest

torch = pytest.importorskip("torch")
from experiments.cale import spacing_gpu as g


@pytest.mark.parametrize("width", [94, 95])
def test_causal_prefix_and_both_shared_path_endpoints(width, monkeypatch):
    p = g.p
    x = torch.arange(8 * width * 32).reshape(8, width, 32).remainder(23).bfloat16()
    x[:, :-40] = x[:1, :-40].clone()
    raw, y = g.edits(x)
    assert torch.equal(y, x[[1, 0, 3, 2, 5, 4, 7, 6]])
    for k, sites in [
        ("lu", [-40, -33, -39]),
        ("lv", [-40, -33, -32]),
        ("lb", p.L + p.B),
        ("ls", p.L + p.S),
        ("ld", p.L + [-37, -30]),
        ("lc", p.L + [-25, -18]),
        ("lr", p.L + p.R),
    ]:
        target = x.clone()
        target[:, sites] = y[:, sites]
        assert torch.equal(raw[k], target)

    def forward(layer, b, h):
        return (h.float() + h.float().roll(1, 1)).bfloat16()

    monkeypatch.setattr(g.st, "forward", forward)
    base, z, log = g.initial(None, None, x)
    assert torch.equal(base, forward(None, None, x))
    g.data.audit([log] * 96)
    for cut, where in (("b", p.B), ("s", p.S)):
        assert torch.equal(z[cut + ".rescue"], z["lj"])
        assert torch.equal(z[cut + ".revert"], z["l"])
        for edit, src, ref in (("keep", "l", "lj"), ("block", "lj", "l")):
            target = z[src].clone()
            target[:, where] = z[ref][:, where]
            assert torch.equal(z[f"{cut}.{edit}"], target)
    assert not torch.equal(z["b.keep"], z["s.keep"])
    x[1, 0, 0] += 1
    with pytest.raises(ValueError, match="prefix"):
        g.edits(x)
