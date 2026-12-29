"""Locate each effect before loss tests, then isolate propagation policy."""

import pytest

from experiments.cale import pivot_fork as p


def test_native_and_intervened_paths_have_a_shared_start():
    s = p.Study()
    a = {frozenset(w) for row in s.panels() for w in row}
    assert len(a) == 192 and a.isdisjoint({frozenset(w) for row in p.PAST for w in row})
    assert len(s.I) == 32 and len(s.metadata(0)["words"]) == 128
    assert len(s.REPLAYS) == 6 and s.I["full"] == 31
    assert s.steps == dict.fromkeys(p.LINEAR, 1)


def test_donor_is_the_clean_opposite_and_restore_is_local():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_fork_gpu as g

    torch.manual_seed(3117)
    with torch.inference_mode():
        c = torch.nn.Conv1d(132, 132, 4, groups=132, padding=3, bias=False).bfloat16()
        bank, _ = g.edge.tap.bank(c, 4, c.weight.clone())

        def run(op, x):
            return torch.nn.functional.silu(op(x)[..., :12])

        x = torch.randn((64, 132, 12), dtype=torch.bfloat16)
        raw = run(c, x)
        donor = x.clone()
        donor[:, 4:, -3] = x[[1, 0] * 32, 4:, -3]
        zero = x.clone()
        zero[:, 4:, -3] = 0
        out, damage, geom = g.apply(c, bank, 4, x, run)
        assert geom.shape == (8, 2, 2, 4) and (damage > 0).all()
        assert (abs(geom[..., 2] - 1) < 0.03).all()
        assert (abs(geom[:, 1, :, 3]) < 0.03).all()
        for tag, i in p.I.items():
            expected = raw.clone()
            if tag == "full":
                expected = run(c, donor)
            elif tag != "clean":
                _mode, site, action = tag.split(".")
                for pos in p.SITES[site]:
                    if action in ("move", "rotate"):
                        expected[..., pos] = out[..., pos]
                    elif action != "restore":
                        expected[..., pos] = run(c, zero if action == "cut" else donor)[
                            ..., pos
                        ]
            assert g.pack(expected)[i].equal(g.pack(out)[i])
        bank["lag1"] = bank["lag0"]
        with pytest.raises(ValueError, match="wrong temporal path"):
            g.apply(c, bank, 4, x, run)


def test_history_policy_does_not_revert_the_current_decision():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_fork_gpu as g

    h = torch.zeros((64, 63, 16))
    z = g.pack(h)
    for mode in p.MODE:
        z[p.I[mode + ".two.swap"], :, -2:] = 1
    g.boundary(h, 45, 32)
    assert z[p.I["last.two.swap"], :, -1].min() == 1
    assert z[p.I["last.two.swap"], :, -2].max() == 0
    assert z[p.I["free.two.swap"], :, -2].min() == 1
    z[1, :, 0] = 1
    with pytest.raises(ValueError, match="upstream drift"):
        g.boundary(h, 45, 32)
