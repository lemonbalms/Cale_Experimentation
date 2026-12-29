"""The causal edits must be complements and must leave the live model intact."""

from types import SimpleNamespace

import pytest


def test_same_normalized_inputs_and_complementary_projection_rows():
    torch = pytest.importorskip("torch")
    from experiments.cale import locus_ops as o

    g = torch.Generator().manual_seed(450)
    original = torch.nn.Linear(6, 8, bias=False)
    edits = {k: torch.nn.Linear(6, 8, bias=False) for k in ("erase", "sham1", "sham2")}
    layer = SimpleNamespace(self_attn=SimpleNamespace(v_proj=original))
    x = torch.randn(1, 94, 6, generator=g)
    for tag in o.p.WEIGHTS:
        if tag == "restore":
            continue
        with o.variant(layer, edits, tag):
            out = [layer.self_attn.v_proj(x) for _ in range(6)]
        assert layer.self_attn.v_proj is original
        src = original(x)
        if tag == "clean":
            assert torch.equal(out[0], src)
        else:
            kind, loc = tag.split(".") if "." in tag else ("erase", tag)
            edit = edits[kind](x)
            target = src.clone()
            for i in range(94):
                if loc in ("all", "swap_all", "only" + str(i)) or (
                    loc.startswith("keep") and loc != "keep" + str(i)
                ):
                    target[:, i] = edit[:, i]
            assert all(torch.equal(t, target) for t in out)
    with pytest.raises(RuntimeError), o.variant(layer, edits, "undo_all"):
        raise RuntimeError("abort")
    assert layer.self_attn.v_proj is original and not edits["erase"]._forward_hooks


def test_key_components_transfer_recover_and_separate_matched_rotations():
    torch = pytest.importorskip("torch")
    from experiments.cale import locus_ops as o

    g = torch.Generator().manual_seed(118)
    for dtype in (torch.float, torch.bfloat16):
        z = {k: torch.randn((1, 94, 32), generator=g).to(dtype) for k in "0kvb"}
        h, d = o.components(z)
        assert torch.equal(h["undo"], z["v"])
        assert torch.equal(h["full"][:, 56:], z["b"][:, 56:])
        assert all(torch.equal(x[:, :56], z["v"][:, :56]) for x in h.values())
        a, k, v, b = [z[t][:, 56:].double() for t in "0kvb"]
        assert torch.equal(h["key"][:, 56:], (v + k - a).to(dtype))
        assert torch.equal(h["interaction"][:, 56:], (b - k + a).to(dtype))
        assert all(
            abs(1 - s) < 0.02 and abs(c) < 0.02
            for m in d.values()
            for s, c in m["controls"]
        )
    with pytest.raises(ValueError, match="vanishing"):
        o.components(z | {"k": z["0"]})
