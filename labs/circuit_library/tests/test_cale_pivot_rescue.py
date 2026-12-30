from types import SimpleNamespace

import pytest

from experiments.cale import pivot_rescue as p
from experiments.cale import pivot_screen_report as screen


def test_plan_binds_every_ending_to_the_same_screened_prefix():
    assert (
        p.lab_plan.digest(p.PLAN)
        == "d9aac0736dc636645be9b69a3e5232d7708effe7a806890f3893ffe46e318221"
    )
    paired = p.groups("paired", {})
    assert [w for g in paired for quartet in g for w in quartet] == [
        w for batch in p.screen.batches()[:48] for w in batch
    ]
    assert len(p.ARMS) == 16 and [p.I["drop" + str(i)] for i in p.LAYERS] == list(
        range(6, 12)
    )


def test_screen_retains_one_order_per_set_and_breaks_ties_by_word():
    groups = [["CB", "AC", "BA"], ["ED", "FD"], ["GH"]]
    rows = {w: {"word": w, "lead": 0} for g in groups for w in g}
    rows["CB"]["lead"] = 2
    rows["FD"]["lead"] = -1
    assert [r["word"] for r in screen.choose(groups, rows)] == ["FD", "AC", "GH"]


def test_projection_matches_dose_after_rounding_and_restores_original():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_rescue_gpu as g

    t.manual_seed(366)
    x = t.randn(4, 3, 4096, dtype=t.bfloat16).repeat(16, 1, 1)
    w = t.randn(2048, 4096, dtype=t.bfloat16)
    rec = SimpleNamespace(weights=g.prior.prior.variants(w, w.clone()))
    for shift in (1, 2, 3):
        inputs = g.project((x,), shift)
        raw = g.g.linear(inputs[0], w)
        row = {}
        z = g.pack(g.restore(inputs, raw, rec, row))
        assert z[0].equal(z[15]) and z[14].equal(z[1]) and z[2].equal(z[4])
        assert g.pack(raw)[1].equal(z[1])
        for a, b, m in row["dose"]:
            assert abs(m / a - 1) <= 0.03 and b > 0
        assert z[:, :, :-1].equal(g.pack(raw)[:, :, :-1])
    with pytest.raises(ValueError, match="zero dose"):
        g.match(z[0, :, -1], z[1, :, -1], z[0, :, -1])


def test_shared_value_replacement_and_lossless_prefix_storage():
    t = pytest.importorskip("torch")
    from experiments.cale import pivot_rescue_gpu as g

    x = t.randn(4, 3, 9).repeat(16, 1, 1)
    view = g.pack(x)
    view[:, :, -1] += t.arange(16)[:, None, None]
    view[14] = view[1]
    for i in p.LAYERS:
        y, delta = g.clamp_shared(x.flatten(0, 1), i)
        assert (delta > 0).all()
        z = g.pack(y.view_as(x))
        for j in range(16):
            assert z[j].equal(view[0 if j in (5, i - 34 + 6) else j])
    assert x.equal(g.expand_state(g.store_state(x), "cpu"))
    x[6, 0, 0] += 10
    with pytest.raises(ValueError, match="prefix"):
        g.store_state(x)
