"""Predictable cue and branch pattern with one deliberately failed rotation."""

import numpy as np

from experiments.cale import pivot_cocoa_report as r


def fixture(monkeypatch):
    def extract(_, i, g, mat, source):
        last = i % 2
        donor = 1 - last if source == "cross" else last
        a = np.broadcast_to(np.array([-1.0, 1.0]) * (1 + donor), (96, 2))
        values = np.stack((a * 0, a), -1)
        delta = a * (1 + last)
        cells = [a * 3 + (delta if k & 8 else 0) for k, _ in r.p.GRID.values()]
        cells.extend([a * 2, a * 2, 2 * a + delta, a * 0])
        z = np.stack(cells, -1)
        truth = np.stack([a * 3, delta, a * 2 + delta], -1)
        forecasts = np.stack([truth * f for f in (0, 0.25, 0.5, 0.75, 1, 1)], -2)
        norms = np.zeros((96, 2, 4, 11))
        norms[:, :, 3, 4] = norms[:, :, 3, 10] = delta
        bad = last and i == 31 and g == "c116" and source == "own" and mat == "raw"
        return {
            "gram": np.tile(np.eye(3) * 4, (96, 2, 1, 1)),
            "streams": np.tile(np.eye(3), (96, 2, 4, 1, 1)),
            "rows": z,
            "plus": z if bad else z * 0,
            "minus": z * 0,
            "norms": norms,
            "values": values,
            "forecast": forecasts,
            "misses": np.zeros((96, 2, 12)),
        }

    monkeypatch.setattr(r.data, "load", lambda _: (None, {}))
    monkeypatch.setattr(r.data, "extract", extract)
    monkeypatch.setattr(
        r.data.prior,
        "context",
        lambda *a, **kw: (None, {"baseline": {"eligible": True}}),
    )

    def native(*args):
        return {k: np.ones((96, 2, 3)) * int(k != "source") for k in r.p.BEHAVIOR}

    monkeypatch.setattr(r.data, "behavior", native)
    return r.main()


def test_all_paths_and_direct_forecast_comparisons(monkeypatch):
    d = fixture(monkeypatch)
    assert d["count"] == 399360 and len(d["panels"]) == 320 and len(d["counts"]) == 160
    q = d["counts"]["D.c116.raw.last.own"]["pos"]
    assert q["solo3"] == q["omit3"] == 7 and q["solo0"] == 0
    assert q["bf16_vs_fp64.live"] == q["r4_vs_fp64.direct"] == 8
    tag = "C.c129.raw.cue.interaction"
    v = d["panels"]["AC1." + tag]
    assert v["intervals"]["solo3"] == [1.0, 1.0, 1.0]
    assert v["signals"]["live"]["fp64"]["exact"] == 384
    assert v["inverse"][3]["fp64"]["pass"]
    assert d["counts"][tag]["pos"]["direct"] == 8
    assert d["counts"][tag]["pos"]["dot3_vs_0"] == 8
    assert "states_exact" not in v
    assert d["panels"]["AC1.C.c129.raw.first.cross"]["both_exact"] == [384] * 6
    assert d["panels"]["AC1.C.c129.raw.last.own"]["behavior"]["live"]["gained"] == 384
    assert v["intervals"]["joint"] == [0.0, 0.0, 0.0]
