import math

import numpy as np
import pytest

from experiments.cale import pivot_route as p
from experiments.cale import trio_stats


def test_four_switches_have_separate_backgrounds_and_no_set_reused():
    known = {frozenset(w) for panel in p.PAST for w in panel}
    assert len(p.I) == len(p.ARMS) == 32
    for key in p.GROUPS:
        study = p.Study(key)
        fresh = {frozenset(w) for panel in study.panels() for w in panel}
        assert len(fresh) == 192 and known.isdisjoint(fresh)
        known.update(fresh)
        assert len(study.metadata(2)["words"]) == 128
        assert set(study.steps) == set(range(25, 40))
        for i in range(25, 40):
            masks = p.masks(study.steps[i])
            for cell in p.CELLS:
                a, b, c, d = map(int, cell)
                sender = b if (i <= 35 if key == "span" else i in (35, 39)) else c
                expected = (sender, d) if i >= 32 else (a, a)
                assert (
                    tuple(int(k not in masks.get(cell, ())) for k in (-3, -2))
                    == expected
                )
            for tag, (src, cut) in p.REPAIRS.items():
                early = (-3, -2) if src[0] == "0" else ()
                assert masks.get(tag, ()) == (early if i < 32 else (cut,))


def test_budget_and_lower_tail_use_all_512_contrasts():
    n = 61440
    x = np.random.default_rng(17).standard_normal((96, 2))
    denom = 40 * p.FAMILY
    rng = np.random.default_rng(37)
    idx = (
        rng.integers(0, 24, size=(n, 4, 24), dtype=np.int32)
        + 24 * np.arange(4)[None, :, None]
    )
    expected = np.sort(x[idx].mean(axis=(1, 2)), axis=0)[(n - 1) // denom]
    assert np.allclose(trio_stats.continuous_lower(x, 37, n, denom=denom), expected)
    y = np.tile([0, 1], 48)
    lower = next(
        i
        for i in range(97)
        if sum(math.comb(96, j) for j in range(i + 1)) * denom >= 2**96
    )
    assert trio_stats.exact_lower(y, denom=denom) == lower / 96
    data = {
        l: {k: {m: np.zeros((96, 2)) for m in p.timing.METRICS.values()} for k in p.I}
        for l in "AB"
    }
    terms = p.terms(data)
    assert len(terms) == 256
    with pytest.raises(ValueError, match="budget"):
        trio_stats.evaluate(terms)


@pytest.mark.parametrize("key", p.GROUPS)
def test_preserves_both_sender_rows_and_recovers_each_cut_for_each_background(key):
    torch = pytest.importorskip("torch")
    from experiments.cale import pivot_route_gpu as g

    study = p.Study(key)
    z = torch.zeros(32, 2, 18, 3, dtype=torch.float64)
    z[9, :, -3] = 2
    h = z.flatten(0, 1)
    audit = {"reads": [], "early": []}
    g.boundary(h, 0, 24, study)
    for i in range(25, 40):
        group = study.steps[i]
        u = g.substitute(h, group)
        for tag in (*p.CELLS, *p.REPAIRS):
            for j in range(-4, 0):
                r = p.I[tag]
                ref = p.I["first"] if j in p.masks(group).get(tag, ()) else r
                assert g.pack(u)[r, :, j].equal(g.pack(h)[ref, :, j])
        # Cumulative sums allow the intermediate row to relay a signal.
        h = h + g.merge(h.cumsum(1), u.cumsum(1), group, i, audit)
        g.boundary(h, 0, i, study)
    assert audit["early"] == list(range(25, 32))
    assert [r[0] for r in audit["reads"]] == list(range(32, 40))
    assert all(np.min(row[1:]) > 0 for row in audit["reads"])
    x = g.pack(h)
    for arm, ref in study.REPLAYS:
        assert x[p.I[arm], :, -1].equal(x[p.I[ref], :, -1])
    for j in range(4):
        for tag in p.CELLS:
            if tag[j] == "0":
                plus = tag[:j] + "1" + tag[j + 1 :]
                assert x[p.I[plus], 0, -1, 0] > x[p.I[tag], 0, -1, 0]
    assert x[p.I["0000"], :, -2].sum() > 0
    x[p.I["0000"], 0, -1, 0] = 1
    with pytest.raises(ValueError, match="leak"):
        g.boundary(h, 0, 39, study)
