import numpy as np
import pytest

from experiments.cale import pivot_lyra as p
from experiments.cale import pivot_lyra_data as data
from experiments.cale import pivot_lyra_report as r


def test_mismatch_or_zero_magnitude_disables_the_comparison():
    a = np.tile([3.0, -3.0], (96, 1))
    d = np.tile([4.0, -4.0], (96, 1))
    x = {
        "coeff": np.tile([0.0, 3.0], (96, 1)),
        "step": a,
        "match": d,
        "norms": {"match": abs(d)},
    }
    y = {"step": d, "norms": {"core": abs(d)}}
    assert data.length(x, y)["ok"]
    x["norms"]["match"][0, 0] = 0
    assert not data.length(x, y)["ok"]
    x["norms"]["match"][:] = 5
    assert not data.length(x, y)["ok"]
    x["match"] = -d
    with pytest.raises(ValueError, match="partner"):
        data.length(x, y)


def test_treatment_leak_and_geometric_misses_are_not_rescues():
    stats = {}
    for key in p.TREATMENTS:
        radius = data.fit.RADIUS * int(key[-1])
        stats[key] = {
            "gram": 2 * radius**2 * np.array([[1.0, 0, 0], [0, 1, -1], [0, -1, 1]]),
            "row_norms": np.full((3, 2), radius),
            "radius": radius,
            "leak": [0.0] * 3,
            "digests": [s * 64 for s in "abc"],
        }
    assert all(v["usable"] for v in data.geometry(stats).values())
    stats["held.1"]["leak"][0] = 0.051
    stats["live.2"]["gram"] *= 1.44
    stats["live.2"]["row_norms"] *= 1.2
    result = data.geometry(stats)
    assert not result["held.1"]["usable"] and not result["live.2"]["usable"]


def test_clean_damage_and_wrong_third_token_block_strong_criterion():
    def state(wins, switches=(0, 1, 1)):
        def panel(v):
            return np.stack([np.full((96, 2), i, dtype=bool) for i in v])

        return {
            "C": panel(wins),
            "T": panel(switches),
            "gap": panel(wins).astype(float) * 4,
        }

    old = state([1, 0, 0])
    ok = state([1, 1, 1], [0, 0, 0])
    lost = state([0, 1, 1], [0, 0, 0])
    miss = state([1, 0, 0], [0, 0, 0])
    edits = dict.fromkeys(p.READERS, old)
    edits.update({"live.1": ok, "held.1": lost, "protected.1": miss})
    cell = {"verdict": {"core": True, "core.7": True}}
    dose = {key: {"usable": True} for key in p.TREATMENTS}
    results = r.reader(cell, old, edits, 0, dose, True)
    assert r.old.count(results) == 204
    for path in ("live", "held"):
        assert results["live.1"]["paths"][path]["strong"]
        assert not results["held.1"]["paths"][path]["protected"]
        assert not results["protected.1"]["paths"][path]["choice"]


def test_positions_are_compared_at_both_common_lengths():
    def frame(a, b, d):
        arms = {}
        for k in (*p.ARMS, *p.HELD):
            n = a if k in ("core", "core.7") else b if k in ("match", "match.7") else 0
            t = np.tile(np.arange(24) < n, 4)[:, None].repeat(2, 1)
            arms[k] = {"T": t, "C": ~t}
        return {
            "arms": arms,
            "step": np.full((96, 2), d),
            "geometry": {k: {"group": {"matched": True}} for k in p.CONTROLS},
            "eligible": {"eligible": True},
            "asked": True,
            "length": {"ok": True},
        }

    l, f = frame(24, 18, 6), frame(0, 6, 4)
    v = dict.fromkeys(("core", "match", "core.7", "match.7"), True)
    out = r.position(l, f, 1, v, v, True)
    assert r.old.count(out) == 22
    for rec in out["paths"].values():
        assert rec["counts"] == [96, 72, 24, 0] and rec["position"] and rec["magnitude"]
    assert r.old.count(r.route(l, f, 0)) == 24
    f["asked"] = False
    assert r.old.count(r.route(l, f, 0)) == 29
