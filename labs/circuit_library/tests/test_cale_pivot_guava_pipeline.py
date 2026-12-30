"""Predictable cue and branch pattern with one deliberately failed rotation."""

import numpy as np

from experiments.cale import pivot_guava_report as r


def fixture(monkeypatch):
    def extract(_, i, g, mat, source):
        last = i % 2
        donor = 1 - last if source == "cross" else last
        a = np.broadcast_to(np.array([-1.0, 1.0]) * (1 + donor), (96, 2))
        values = np.stack((a * 0, a), -1)
        delta = a * (1 + last)
        cells = [a * 3 + (delta if k & 4 else 0) for k in r.p.STATES[:10]]
        cells.extend([3 * a + delta, 3 * a, 2 * a + delta, a * 0])
        z = np.stack(cells, -1)
        truth = np.stack([a * 3, delta, a * 2 + delta], -1)
        forecasts = np.stack([truth * 0, truth * 0.5, truth], -2)
        norms = np.zeros((96, 2, 4, 10))
        norms[:, :, 2, 4] = norms[:, :, 2, 9] = delta
        bad = last and i == 31 and g == "c116" and source == "own" and mat == "raw"
        return {
            "gram": np.tile(np.eye(3), (96, 2, 1, 1)),
            "rows": z,
            "plus": z if bad else z * 0,
            "minus": z * 0,
            "norms": norms,
            "values": values,
            "forecast": forecasts,
            "misses": np.zeros((96, 2, 4)),
        }

    monkeypatch.setattr(r.data, "load", lambda _: (None, {}))
    monkeypatch.setattr(r.data, "extract", extract)
    monkeypatch.setattr(
        r.data.prior,
        "context",
        lambda *a, **kw: (None, {"baseline": {"eligible": True}}),
    )
    return r.main()


def test_all_paths_and_direct_forecast_comparisons(monkeypatch):
    d = fixture(monkeypatch)
    assert d["count"] == 230400 and len(d["panels"]) == 320 and len(d["counts"]) == 160
    q = d["counts"]["D.c116.raw.last.own"]["pos"]
    assert q["solo2"] == q["omit2"] == 7 and q["solo0"] == 0
    assert q["geometry_vs_cache.live"] == q["rounded_vs_cache.direct"] == 8
    tag = "C.c129.raw.cue.interaction"
    v = d["panels"]["AC1." + tag]
    assert v["intervals"]["solo2"] == [1.0, 1.0, 1.0]
    assert v["signals"]["live"]["cache"]["exact"] == 384
    assert v["inverse"][2]["cache"]["pass"]
    assert d["counts"][tag]["pos"]["direct"] == 8
    assert d["counts"][tag]["neg"]["solo0_vs_2"] == 8
    assert "states_exact" not in v
    assert d["panels"]["AC1.C.c129.raw.first.cross"]["both_exact"] == [384, 384]
