import numpy as np
import pytest

from experiments.cale import pivot_factor as p


def test_unique_frozen_design():
    assert len({frozenset(w) for g in p.existing() + p.panels() for w in g}) == 1176
    assert p.inputs_for("factor", p.PLAN, p.panels())["meta"][1]["start"] == [46, 46]
    assert len(p.ARMS) == len(p.I) == 32
    assert len(p.SITES["tail"]) == len(p.SITES["seps"]) == 7
    assert set(p.SITES["tail"] + p.SITES["seps"] + p.SITES["letters"]) == set(range(18))


def test_interaction_sign_and_cut_direction():
    x = {t: {m: np.zeros((96, 2)) for m in p.METRICS.values()} for t in p.ARMS}
    for bg in ("add", "cut"):
        for name, n in zip(p.cells("tail", bg), (1, 4, 3, 5), strict=True):
            x[name]["swing"][:, 0] = n
        z = p.effects(x, "tail", bg, "swing")
        assert np.all(z["L"][:, 0] == 5) and np.all(z["F"][:, 0] == 3)
        assert np.all(z["interaction"][:, 0] == -1)
    terms = p.terms(x)
    assert len(terms) == 124
    assert terms["negative.cut.0.swing.margin"][0].min() == 1
    assert terms["negative.cut.1.swing.margin"][0].max() == 0


def test_source_and_destination_positions():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_factor_gpu as run

    h = torch.arange(64 * 29 * 4).view(64, 29, 4)
    src = run.pack(h)
    for i in (20, 23):
        paths = list(run.layout(i))
        assert len(paths) == 16
        z = run.pack(run.hybrid(h, 11, paths))
        alt = h.clone()
        alt[16:] += 101
        y = run.pack(run.merge(h, alt, 11, paths))
        for name, j in list(p.I.items())[8:]:
            op, site, kind = name.split(".")
            for k in range(29):
                on = i in p.PATHS[kind]
                donor = int(op == "add") if on and 3 <= k < 11 else j
                assert z[j, :, k].equal(src[donor, :, k])
                assert y[j, :, k].equal(
                    src[j, :, k] + 101 * int(on and k - 11 in p.SITES[site])
                )


def test_complementary_replay_is_exact_and_guarded():
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_factor_gpu as run

    h = torch.arange(2 * 29 * 4, dtype=torch.float32).view(2, 29, 4).repeat(32, 1, 1)
    for i in range(15, 40):
        z = h.cumsum(1)
        if 20 <= i <= 27:
            paths = list(run.layout(i))
            z = run.merge(z, run.hybrid(h, 11, paths).cumsum(1), 11, paths)
        h = run.boundary(h + z / 23, 11, i)
    v = run.pack(h)
    for a, b in p.REPLAYS:
        assert v[p.I[a]].equal(v[p.I[b]])
    v[p.I["add.all.F"], 1, 15, 1] += 100
    with pytest.raises(ValueError):
        run.boundary(h, 11, 39)
