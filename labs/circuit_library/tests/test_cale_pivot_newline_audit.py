"""Rebuild the signed differences, paired outcomes and wording tests from raw scores."""

import json
from math import comb

import numpy as np
import pytest
from test_cale_pivot_newline_report import fixture, result

from experiments.cale import pivot_newline as p
from experiments.cale import pivot_newline_verify as verify


def independent(grid, other):
    # Four V differences give the eight original corners, across Q and K.
    def interaction(src, k, v, g=0):
        def diff(q):
            return src[q, g, k, v] - src[q, g, k, "none"]

        return diff(0) - diff(1)

    def j(src, k, v, g=0):
        return interaction(src, k, v, g) - interaction(src, "none", v, g)

    out = {}
    for g, code in enumerate(("whole", "gate")):
        a, b = [interaction(grid, k, "all", g) for k in ("none", "all")]
        out[code] = b - a
        out["peerGate" if g else "peer"] = b - a - j(other, "all", "all", g)
        out["gateFlip" if g else "flip"] = np.where((a < 0) & (b > 0), 0.5, -0.5)
    comparisons = {"late": ("early", "markers")}
    parents = {"border": "active"}
    for role in ("key", "value", "both"):

        def role_effect(src, s, role=role):
            return j(
                src, "all" if role == "value" else s, "all" if role == "key" else s
            )

        for edit in ("put", "back"):
            key = role + "." + edit + "."
            for s in p.REGIONS:
                if edit == "put":
                    a, b = [role_effect(src, s) for src in (grid, other)]
                else:
                    a, b = [
                        j(src, "all", "all") - role_effect(src, "no_" + s)
                        for src in (grid, other)
                    ]
                out[key + s] = a
                out[key + "peer." + s] = a - b
            out[key + "half.active"] = out[key + "active"] - out["whole"] * 0.5
            out[key + "half.late"] = out[key + "late"] - out["whole"] / 2
            a = out[key + "user"]
            b = out[key + "assistant"]
            pair = out[key + "late"]
            out[key + "vsUser"] = pair - a
            out[key + "vsAssistant"] = pair - b
            out[key + "userLead"] = a - b
            out[key + "nonadditive"] = pair - (a + b)
            out[key + "residual"] = out["whole"] - pair
            for s, parent in parents.items():
                out[key + "half." + s] = out[key + s] - out[key + parent] / 2
            for s, controls in comparisons.items():
                for control in controls:
                    out[key + "over." + s + "." + control] = (
                        out[key + s] - out[key + control]
                    )
    assert set(out) == set(p.COMPARE)
    return out


def assert_probability(x, entry, valid):
    a, b = int((x > 0).sum()), int((x < 0).sum())
    prob = sum(comb(a + b, k) for k in range(b + 1)) / 2 ** (a + b)
    q = [int(np.sign(v).sum()) for v in np.split(x, 4)]
    assert (entry["positive"], entry["negative"], entry["quarters"]) == (a, b, q)
    assert entry["p"] == pytest.approx(prob, abs=0, rel=1e-9)
    assert entry["passed"] == bool(
        valid and prob < 0.025 / 524288 and min(q) > 0 and x.mean() > 0
    )


def test_analytic_cross_region_case_and_two_sided_tails():
    a, b = fixture(61, 58) + fixture(58, 59), fixture(34, 38)
    expected = independent(*(dict(zip(p.CORNERS, t, strict=True)) for t in (a, b)))
    actual = result(a, b)
    for key, x in expected.items():
        assert x.mean() == actual["means"][key]
        assert_probability(x, actual["tests"][key]["positive"], True)
        assert_probability(-x, actual["tests"][key]["negative"], True)


def natural_outcomes(events, h, rec):
    base = events["native"]
    both = events[f"h{h}q1g0-all-all"]
    lost = base & ~both
    for role in ("key", "value", "both"):
        for s in p.REGIONS:

            def pattern(name, role=role):
                k = "all" if role == "value" else name
                v = "all" if role == "key" else name
                return events[f"h{h}q1g0-{k}-{v}"]

            undo = pattern("no_" + s)
            recovered = lost & undo
            assert rec["recovery"][role + "." + s] == {
                "lost": lost.sum(),
                "back": recovered.sum(),
                "newLoss": (base & both & ~undo).sum(),
                "both": (recovered & ~pattern(s)).sum(),
            }


@pytest.mark.skipif(
    not (p.ROOT / "pivot-newline.json").exists(), reason="private scores"
)
def test_every_tail_recovery_pair_and_block_interval():
    doc = json.loads((p.ROOT / "pivot-newline.json").read_bytes())
    jobs, meta = verify.load()
    assert all(doc[k] == v for k, v in meta.items())
    groups = {}
    total = 0
    cues = {}
    for n, row in enumerate(doc["rows"]):
        i, z = divmod(n, 2)
        assert (row["row"], row["placement"]) == (i, z)

        def weave(items, z=z):
            return np.stack(items)[:, z::2].swapaxes(0, 1).reshape(96, -1)

        def native(j):
            a = weave([job[j]["live"]["native"] for job in jobs])
            rival = np.where(a[:, 0] == a[:, 4], a[:, 5], a[:, 4])
            margins = (a[:, 0] - rival).reshape(4, 24)
            return (
                (margins > 0).sum() >= 80
                and (margins > 0).sum(1).min() >= 17
                and margins.mean(1).min() > 0
            )

        valid = bool(native(i) and native(i ^ 1))
        assert valid == row["eligible"]
        flips = {}
        for stage in ("pre", "post", "fixed", "live"):
            grid = {}
            for h in (6, 7):
                by_corner = {}
                events = {}
                for t, corner in enumerate(p.CORNERS):
                    if stage in ("fixed", "live"):
                        name = p.arm(h, *corner)
                        a = weave([job[i][stage][name] for job in jobs])
                        by_corner[corner] = a[:, 0] - a[:, 1]
                        events[name] = (a[:, 0] == a[:, 4]) & (a[:, 4] > a[:, 5])
                        assert row[stage]["events"][name]["wins"] == events[name].sum()
                        margin = a[:, 0] - np.where(
                            a[:, 0] == a[:, 4], a[:, 5], a[:, 4]
                        )
                        wanted = [
                            a[:, 0].mean(),
                            by_corner[corner].mean(),
                            margin.mean(),
                        ]
                        np.testing.assert_allclose(
                            row[stage]["scores"][name], wanted, rtol=1e-9, atol=1e-8
                        )
                    else:
                        by_corner[corner] = weave(
                            [
                                job[i]["local"][str(h)][int(stage == "post")][t]
                                for job in jobs
                            ]
                        ).flatten()
                if events:
                    natural_outcomes(events, h, row[stage][str(h)])
                grid[h] = by_corner
            for h, other in ((7, 6), (6, 7)):
                a = independent(grid[h], grid[other])
                block, c, w, q = p.indices(i)
                assert c == row["context"] and block + 1 == row["block"]
                assert p.LABELS[w] == row["word"] and ("first", "last")[q] == row["cue"]
                cues[block, c, w, q, z, stage, str(h)] = (
                    valid,
                    a["value.put.user"] - a["value.put.assistant"],
                    a["both.back.border"] - 0.5 * a["both.back.active"],
                )
                rec = row[stage][str(h)]
                flips[stage, h] = a["flip"] > 0
                for name, x in a.items():
                    assert rec["means"][name] == pytest.approx(x.mean(), abs=1e-8)
                    for side, sign in (("positive", 1), ("negative", -1)):
                        assert_probability(sign * x, rec["tests"][name][side], valid)
                        total += 1
                    groups.setdefault((row["context"], stage, str(h), name), []).append(
                        x
                    )
        both = {
            h: flips["pre", h] & flips["post", h] & flips["live", h] for h in (6, 7)
        }
        assert row["paired"]["shared"] == (both[6] & both[7]).sum()
        for h in (6, 7):
            assert row["paired"][f"{h}.through"] == both[h].sum()
    assert total == 115200
    rng = np.random.default_rng(778664)
    w = (
        np.hstack([rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)])
        / 192
    )
    for (c, stage, h, k), items in groups.items():
        x = np.stack(
            [np.mean(block, axis=0) for block in (items[:8], items[8:])]
        ).flatten()
        lo, mean, hi = doc["summary"][c][stage][h]["ci"][k]
        assert mean == pytest.approx(x.mean(), abs=1e-8)
        assert np.allclose(
            np.quantile(w @ x, [0.025, 0.975]), [lo, hi], rtol=1e-9, atol=1e-8
        )

    extra = 0
    for c, group in enumerate(doc["summary"]):
        for stage in p.STAGES:
            for head in ("6", "7"):
                pairs = group[stage][head]["wording"]
                xs = []
                for ix, entry in enumerate(pairs["rows"]):
                    block, z = divmod(ix, 2)
                    assert entry["block"] == block + 1 and entry["placement"] == z
                    f, l, g, m = [
                        cues[block, c, t, q, z, stage, head]
                        for t in (0, 1)
                        for q in (0, 1)
                    ]
                    ok = all(r[0] for r in (f, l, g, m))
                    assert entry["eligible"] == ok
                    a = (l[1] + f[1]) * 0.5
                    b = -(m[1] + g[1]) * 0.5
                    x = [a, b, a + b, f[2] - l[2], m[2] - l[2]]
                    xs.append(x)
                    for key, vec in zip(
                        (
                            "listRank",
                            "sequenceRank",
                            "crossover",
                            "weakerThanFirst",
                            "weakerThanSequence",
                        ),
                        x,
                        strict=True,
                    ):
                        for side, sign in (("positive", 1), ("negative", -1)):
                            assert_probability(
                                sign * vec, entry["tests"][key][side], ok
                            )
                            extra += 1
                scores = np.concatenate(
                    [(np.array(xs[a]) + np.array(xs[a + 1])) / 2 for a in (0, 2)],
                    axis=1,
                )
                for k, y in zip(p.PAIRED, scores, strict=True):
                    lo, mean, hi = pairs["ci"][k]
                    assert np.allclose(
                        np.quantile(w @ y, [0.025, 0.975]),
                        [lo, hi],
                        rtol=1e-9,
                        atol=1e-8,
                    )
                    assert mean == pytest.approx(y.mean(), abs=1e-8)
                    assert pairs["positive"][k] == sum(
                        r["tests"][k]["positive"]["passed"] for r in pairs["rows"]
                    )
                for role in p.MODES:
                    for edit in ("put", "back"):
                        k = f"{role}.{edit}"

                        def items(key, c=c, stage=stage, head=head):
                            return np.concatenate(groups[c, stage, head, key])

                        pred = items(k + ".user") + items(k + ".assistant")
                        obs = items(k + ".late")
                        meta = group[stage][head]["fit"][k]
                        assert meta["sumToJoint"]["mae"] == pytest.approx(
                            np.abs(obs - pred).mean(), abs=1e-8
                        )
                        assert meta["jointToWhole"]["mae"] == pytest.approx(
                            np.abs(items("whole") - obs).mean(), abs=1e-8
                        )
    assert extra == 960 and doc["tails"] == [total, extra]
