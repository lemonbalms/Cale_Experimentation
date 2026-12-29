import pytest

torch = pytest.importorskip("torch")
from experiments.cale import match_gpu as g


def test_each_mode_changes_only_declared_sites_with_correct_xor_pair():
    raw = torch.randn(
        8, 94, 128, generator=torch.Generator().manual_seed(207)
    ).bfloat16()
    raw[:, :-40] = 1
    idx = torch.arange(8)
    rows = g.p.generate(next(iter(g.p.SEEDS)))
    for row in [rows[0], rows[16]]:
        for mode in g.p.MODES:
            donor, site = mode.split("-")
            pos = g.positions(row, site)
            x = raw.clone()
            if donor == "number":
                x[:, pos["first_tag"]] = 0
            if donor == "outside" and not pos["region"]:
                x[4:, pos["target"]] = x[:4, pos["target"]]
            backup = x.clone()
            record = {}
            arms = g.edits(x, pos, donor, record)
            assert torch.equal(x, backup)
            for k, v in arms.items():
                locations = pos["other" if k == "other" else "target"]
                expected = x[idx ^ g.p.MASKS[donor]][:, locations]
                if k in ("edit", "other"):
                    assert torch.equal(v[:, locations], expected)
                else:
                    d = (v[:, locations].double() - x[:, locations].double()).norm(
                        dim=-1
                    )
                    ref = (expected.double() - x[:, locations].double()).norm(dim=-1)
                    torch.testing.assert_close(d, ref, rtol=1e-10, atol=1e-12)
                v[:, locations] = x[:, locations]
                assert torch.equal(v, x)


def test_block_keep_and_full_reversal_are_independent_of_each_other():
    a = torch.randn(8, 94, 128).bfloat16()
    b = a.roll(1, 0)
    row = g.p.generate(next(iter(g.p.SEEDS)))[16]
    for site in g.p.SITES:
        pos = g.positions(row, site)
        v = g.paths(a, b, pos, {})
        assert len(v) == 9
        for key, src, ref in [("block", b, a), ("keep", a, b)]:
            ids = pos["target"]
            assert torch.equal(v[key][:, ids], ref[:, ids])
            v[key][:, ids] = src[:, ids]
            assert torch.equal(v[key], src)
            v[key].zero_()
        assert torch.equal(v["revert"], a) and torch.equal(v["rescue"], b)
        assert torch.equal(v["near"][:, pos["other"]], a[:, pos["other"]])
        y = g.before(b.clone(), a, "edit", pos)
        assert torch.equal(y[:, : pos["target"][0]], a[:, : pos["target"][0]])


def test_rejects_moved_future_and_invalid_replays():
    assert len(g.KEYS) == 53
    x = torch.randn(8, 94, 64).bfloat16()
    x[:, :-40] = 1
    pos = g.positions(g.p.generate(next(iter(g.p.SEEDS)))[0], "tag")
    for d in ("number", "outside"):
        with pytest.raises(ValueError, match="future"):
            g.edits(x, pos, d, {})
    dense = torch.zeros(53, 8, 4)
    for key in ("live.rescue", "lock.revert.fixed", "lock.edit", "live.keep.n0"):
        z = dense.clone()
        z[g.KEYS.index(key), 3, 1] = 1
        with pytest.raises(ValueError):
            g.validate(z, True)
