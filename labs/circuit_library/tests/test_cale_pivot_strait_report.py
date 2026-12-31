"""Synthetic identification, withholding and an independent audit of the measured grid."""

import json
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_strait as p
from experiments.cale import pivot_strait_report as r


def toy(kpos=40, vpos=55, strength=1):
    return np.array(
        [
            np.full(
                96,
                12
                - strength
                * q
                * (vpos in p.SITES[v])
                * (2 * (kpos in p.SITES[k]) - 1)
                * (1 + g),
                float,
            )
            for q, g, k, v in p.CORNERS
        ]
    )


def analyze(grid, peer=None, ready=True):
    a = r.measure(grid)
    b = r.measure(peer if peer is not None else np.zeros_like(grid))
    return r.analyze(r.with_comparisons(a, b), ready)


def test_localization_requires_restoration_and_matched_controls():
    arm = analyze(toy())
    assert all(
        arm["verdict"][name]
        for name in (
            "reversal",
            "items",
            "key.matched",
            "value.matched",
            "both.sibling",
        )
    )
    assert arm["flips"] == {"flip": 96, "gateFlip": 96}
    assert arm["means"]["whole"] == 2 and arm["means"]["gate"] == 4
    assert arm["means"]["key.back.ends"] == 2
    assert arm["tests"]["whole"]["positive"]["p"] == 2.0**-96
    assert arm["means"]["map.ends.ends"] == 2
    x = analyze(toy(23, 46))
    assert x["verdict"]["key.cue"] and x["verdict"]["value.middle"]
    assert x["means"]["map.cue.middle"] == 2
    assert not x["verdict"]["key.matched"] and not x["verdict"]["value.ends"]
    equal = analyze(toy(), toy())
    assert equal["verdict"]["reversal"] and not equal["verdict"]["exceedsSibling"]
    assert not equal["verdict"]["both.sibling"]
    overlap = analyze(toy() + toy(43, 52))
    assert overlap["verdict"]["key.ends"] and not overlap["verdict"]["key.matched"]
    grid = toy()
    grid[r.CORNERS[1, 0, "no_ends", "all"]] = grid[r.CORNERS[1, 0, "all", "all"]]
    assert not analyze(grid)["verdict"]["key.ends"]


def test_weak_cues_wrong_sign_and_incomplete_regions_do_not_pass():
    assert not any(analyze(toy(), ready=False)["verdict"].values())
    grid = toy()
    for i, (_, g, _, _) in enumerate(p.CORNERS):
        if g:
            grid[i] *= -1
    v = analyze(grid)["verdict"]
    assert v["originalGate"] and not v["oppositeGate"] and not v["reversal"]
    weak = toy()
    weak[:, :24] = 0
    assert not analyze(weak)["verdict"]["reversal"]
    with pytest.raises(ValueError, match="grid"):
        r.measure(grid[:-1])
    grid[0, 0] = np.nan
    with pytest.raises(ValueError, match="grid"):
        r.measure(grid)


def test_matching_condition_means_does_not_imply_matching_inputs():
    grid = toy()
    for i, (_, _, k, _) in enumerate(p.CORNERS):
        grid[i, slice(0, 48) if k == "all" else slice(48, None)] = 12
    out = analyze(grid)
    assert out["verdict"]["reversal"] and not out["verdict"]["items"]
    assert out["flips"]["flip"] == 0


def test_gate_leak_or_missing_corner_is_rejected():
    z = np.zeros((2, 152, 64))
    row = {"local": {"7": z, "6": z.copy()}, "verified": 152}
    r.verify.validate_local(row)
    z[0, -1, 1] = 1
    with pytest.raises(ValueError, match="gate leakage"):
        r.verify.validate_local(row)
    row["local"]["7"] = z[:, :-1]
    with pytest.raises(ValueError, match="local stages"):
        r.verify.validate_local(row)


def test_recovery_counts_only_lost_originals_and_tracks_new_losses():
    y = np.zeros((96, 8))
    y[:, 0] = y[:, 4] = 1
    grid = {k: y.copy() for k in p.NAMES}
    grid[p.arm(7, 1, 0, "all", "all")][:3, 0] = 0
    grid[p.arm(7, 1, 0, "ends", "all")][0, 0] = 0
    grid[p.arm(7, 1, 0, "no_ends", "all")][2:4, 0] = 0
    assert r.recover(grid, 7)["key.ends"] == {
        "lost": 3,
        "back": 2,
        "newLoss": 1,
        "both": 1,
    }


def independent(grid, other):
    # Compute the eight-corner difference as the change in the V effect.
    def j(k, v, g=0, source=grid):
        def inc(key):
            return sum(
                ((-1) ** (q + a + 1)) * source[q, g, key, v if a else "none"]
                for q in (0, 1)
                for a in (0, 1)
            )

        return inc(k) - inc("none")

    result = {}
    for g, label in enumerate(("whole", "gate")):

        def pair(key, g=g):
            return (
                grid[1, g, key, "none"]
                - grid[0, g, key, "none"]
                - grid[1, g, key, "all"]
                + grid[0, g, key, "all"]
            )

        a, b = pair("none"), pair("all")
        result[label] = j("all", "all", g)
        result["peerGate" if g else "peer"] = result[label] - j("all", "all", g, other)
        result["gateFlip" if g else "flip"] = np.where((a < 0) & (b > 0), 0.5, -0.5)
    for mode in ("key", "value", "both"):

        def swap(source, s, mode=mode):
            return j(
                s if mode != "value" else "all",
                s if mode != "key" else "all",
                source=source,
            )

        for s in p.GROUPS if mode == "both" else p.REGIONS:
            result[mode + ".put." + s] = swap(grid, s)
            result[mode + ".back." + s] = result["whole"] - swap(grid, "no_" + s)
        result[mode + ".putExcess.peer"] = swap(grid, "ends") - swap(other, "ends")
        result[mode + ".backExcess.peer"] = (
            result["peer"] - swap(grid, "no_ends") + swap(other, "no_ends")
        )
        if mode != "both":
            for name in ("next", "inner"):
                result[mode + ".putExcess." + name] = swap(grid, "ends") - swap(
                    grid, name
                )
                result[mode + ".backExcess." + name] = swap(grid, "no_" + name) - swap(
                    grid, "no_ends"
                )
    assert set(result) == set(p.COMPARE)
    return result


def assert_probability(x, entry, valid):
    a, b = int((x > 0).sum()), int((x < 0).sum())
    prob = sum(comb(a + b, k) for k in range(b + 1)) / 2 ** (a + b)
    q = [int(np.sign(v).sum()) for v in np.split(x, 4)]
    assert (entry["positive"], entry["negative"], entry["quarters"]) == (a, b, q)
    assert entry["p"] == pytest.approx(prob, abs=0, rel=1e-9)
    assert entry["passed"] == bool(
        valid and prob < 0.025 / 524288 and min(q) > 0 and x.mean() > 0
    )


def test_independent_eight_corner_differences_and_opposite_direction():
    a, b = toy(23, 43), toy(40, 55)
    u = independent(
        dict(zip(p.CORNERS, a, strict=True)), dict(zip(p.CORNERS, b, strict=True))
    )
    ans = analyze(a, b)
    for name, x in u.items():
        assert x.mean() == ans["means"][name]
        assert_probability(x, ans["tests"][name]["positive"], True)
        assert_probability(-x, ans["tests"][name]["negative"], True)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-strait.json").exists(), reason="private scores"
)
def test_all_39936_tails_and_bootstrap_from_original_measurements():
    doc = json.loads((p.ROOT / "pivot-strait.json").read_bytes())
    jobs, meta = r.verify.load()
    assert all(doc[k] == v for k, v in meta.items())
    total = 0
    groups = {}
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)

        def weave(items, z=z):
            return np.stack(items)[:, z::2].swapaxes(0, 1).reshape(96, -1)

        def baseline(j):
            y = weave([job[j]["live"]["native"] for job in jobs])
            m = (y[:, 0] - np.where(y[:, 0] == y[:, 4], y[:, 5], y[:, 4])).reshape(
                4, 24
            )
            return (
                (m > 0).sum() >= 80
                and (m > 0).sum(1).min() >= 17
                and m.mean(1).min() > 0
            )

        ready = bool(baseline(i) and baseline(i ^ 1))
        assert ready == row["eligible"]
        for stage in p.STAGES:
            grids = {}
            for h in p.HEADS:
                grid = {}
                for t, args in enumerate(p.CORNERS):
                    if stage in p.READS:
                        name = p.arm(h, *args)
                        y = weave([job[i][stage][name] for job in jobs])
                        grid[args] = y[:, 0] - y[:, 1]
                        assert row[stage]["events"][name]["wins"] == int(
                            ((y[:, 0] == y[:, 4]) & (y[:, 4] > y[:, 5])).sum()
                        )
                    else:
                        loc = int(stage == "post")
                        grid[args] = weave(
                            [job[i]["local"][str(h)][loc][t] for job in jobs]
                        ).flatten()
                grids[h] = grid
            for h, other in ((7, 6), (6, 7)):
                data = independent(grids[h], grids[other])
                rec = row[stage][str(h)]
                for k, x in data.items():
                    assert rec["means"][k] == pytest.approx(x.mean(), abs=1e-8)
                    for sign, side in ((1, "positive"), (-1, "negative")):
                        assert_probability(x * sign, rec["tests"][k][side], ready)
                        total += 1
                    groups.setdefault((row["context"], stage, str(h), k), []).append(x)
    assert total == 39936
    rng = np.random.default_rng(778653)
    w = (
        np.hstack([rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)])
        / 192
    )
    for (c, stage, h, key), items in groups.items():
        x = np.stack(
            [np.mean(block, axis=0) for block in (items[:8], items[8:])]
        ).flatten()
        lo, mean, hi = doc["summary"][c][stage][h]["ci"][key]
        assert mean == pytest.approx(x.mean(), abs=1e-8)
        assert np.allclose(
            np.quantile(w @ x, [0.025, 0.975]), [lo, hi], rtol=1e-9, atol=1e-8
        )
