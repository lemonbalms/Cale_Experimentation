"""Independent oracle for all-token and one-site signal removal."""

import pytest

from experiments.cale import pivot_splice as p


def test_splice_frozen_inputs():
    s = p.Study()
    past = {frozenset(w) for row in p.PAST for w in row}
    fresh = {frozenset(w) for row in s.panels() for w in row}
    assert len(fresh) == 192 and not past & fresh
    assert len(s.metadata(0)["words"]) == 128
    assert all(s.I[v] == i for i, v in p.REF.items()) and len(s.I) == 32
    assert s.REPLAYS == tuple(("restore." + tag, tag) for tag in p.BACKGROUNDS)


def test_single_edge_removal_and_restoration_are_complementary():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_splice_gpu as g

    torch.manual_seed(4435)
    with torch.inference_mode():
        c = torch.nn.Conv1d(132, 132, 4, padding=3, groups=132, bias=False).bfloat16()
        kernels, _ = g.tap.bank(c, 4, c.weight.clone())
        h = torch.randn((64, 132, 13), dtype=torch.bfloat16)
        for rows in g.ROWS.values():
            g.pack(h)[rows] = g.pack(h)[g.TARGET]

        def run(module, y):
            return torch.nn.functional.silu(module(y)[..., :13])

        out, damage, geo = g.apply(c, kernels, 4, h, run)
        orig = g.pack(run(c, h))
        x = h.clone()
        x[:, 4:, -3] = 0
        impulse = g.pack(run(c, x))
        mask = g.pack(run(kernels["lag1"], h))
        assert (damage > 0).all() and geo.shape == (2, 2, 3, 2, 4)
        assert (abs(geo[..., 2] - 1) < 0.03).all() and (
            abs(geo[:, 1, ..., 3]) < 0.03
        ).all()
        for edit, base, change in (("cut", orig, impulse), ("rescue", mask, orig)):
            j = g.ROWS[edit]
            want = base[j].clone()
            want[..., -2] = change[j, ..., -2]
            assert g.pack(out)[j].equal(want)
            for ctrl, pos in (("move", -3), ("rotate", -2)):
                k = g.ROWS[edit + "_" + ctrl]
                diff = g.pack(out)[k].float() - base[k].float()
                assert diff[..., pos].norm() > 0
                diff[..., pos] = 0
                assert not diff.any()
        assert g.pack(out)[g.ROWS["restore"]].equal(orig[g.TARGET])
        kernels["restore"] = kernels["lag1"]
        with pytest.raises(ValueError, match="filter isolation"):
            g.apply(c, kernels, 4, h, run)
