"""No model needed for mask, cue and differential tracing tests."""

import pytest

from experiments.cale import pivot_diction as p

torch = pytest.importorskip("torch")
from experiments.cale import pivot_diction_gpu as g
from experiments.cale import pivot_diction_prefix as prefix


def fake(n):
    return {
        "q": torch.full((2, 8192), float(n)),
        "k": torch.full((2, 64, 6), n),
        "v": torch.full((2, 64, 6), -n),
    }


def test_reciprocal_factor_and_site_masks_match_donor_order():
    a, b = fake(1), fake(2)
    for m in p.MASKS:
        x = g.patch(a, b, m)
        y = g.patch(b, a, p.complement(m))
        assert all(y[k].equal(x[k]) for k in a)
        if m in p.CUBE:
            q = x["q"].reshape(2, 16, 2, 256)
            assert (q[:, :, 0] == 1 + int("Q" in m)).all()
            assert (q[:, :, 1] == 1 + int("G" in m)).all()
            for k in "kv":
                assert x[k].equal((b if k.upper() in m else a)[k])
        elif m in p.PATCHES:
            roles, sites = p.PATCHES[m]
            for k in "kv":
                changed = (x[k] != a[k]).any(2)[0].nonzero().flatten().tolist()
                assert changed == (list(sites) if k in roles else [])
    assert a["v"].eq(-1).all()


def test_gates_follow_home_during_question_swap_and_values_are_local():
    a, b = fake(1), fake(2)
    d = dict(g.corners(a, b, True))
    assert len(d) == 15
    for q, k, site in p.TERMS:
        x = d[q, k, site]
        assert x["k"].equal((a, b)[k]["k"])
        assert x["q"].reshape(2, 16, 2, 256)[:, :, 0].eq(1 + q).all()
        assert g.core.gate(x["q"]).eq(1).all()
        assert (x["v"] != a["v"]).any(2)[0].nonzero().flatten().tolist() == [site]
    for name, sites in p.RESTORE.items():
        assert (d["back." + name]["v"] == a["v"]).all(2)[
            0
        ].nonzero().flatten().tolist() == list(sites)


def test_probe_compares_same_cue_and_rejects_leakage():
    h = torch.zeros(64, 64, 3, dtype=torch.bfloat16)
    change = h.clone()
    change[:, 18] = 2
    watch = prefix.Probe()
    for i, y in enumerate((h, h, change, change)):
        watch(0, i, y)
    assert watch.rows[0][1][0][1] == 32 and watch.rows[0][0][1][1] == 32 * 12
    change[:, 17] = 1
    with pytest.raises(ValueError, match="before word"):
        for i, y in enumerate((h, h, change), 4):
            watch(0, i, y)
    with pytest.raises(ValueError, match="coverage"):
        watch.finish()
