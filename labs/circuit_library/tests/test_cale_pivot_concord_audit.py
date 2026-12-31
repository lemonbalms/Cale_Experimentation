"""Reconstruct all tested quantities directly from serialized score and dose arrays."""

import json
from collections import defaultdict
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_concord as p
from experiments.cale import pivot_concord_verify as verify


def win(x):
    return (x[:, 0] == x[:, 4]) & (x[:, 4] > x[:, 5])


def margin(x):
    return x[:, 0] - np.where(x[:, 0] == x[:, 4], x[:, 5], x[:, 4])


def eligible(x):
    quarter = margin(x).reshape(4, 24)
    return (
        win(x).sum() >= 80
        and (quarter > 0).sum(1).min() >= 17
        and quarter.mean(1).min() > 0
    )


def raw_effects(y):
    def read(e, c):
        return y[p.arm(e, *c)]

    def action(e, site):
        # Direct eight-corner factorial, with the unswapped and alternate V.
        return sum(
            ((-1) ** (q + int(k == "all") + int(v == site)))
            * (read(e, (q, k, v))[:, 0] - read(e, (q, k, v))[:, 1])
            for q in (0, 1)
            for k in ("none", "all")
            for v in ("none", site)
        )

    values = {}
    for e in p.STATES:
        base = read(e, (0, "none", "none"))
        full = action(e, "all")
        values[e] = np.stack(
            [
                action(e, "late"),
                full - action(e, "no_late"),
                full,
                base[:, 0] - base[:, 1],
                margin(base),
            ]
        )
    sites = {}
    for j, key in enumerate(("put", "back")):
        x = values["restore"][j]
        all_j = values["restore"][2]
        sites[key + "Site"] = [x, x - 0.5 * all_j] + [
            x - action("restore", s)
            if j == 0
            else x + action("restore", "no_" + s) - all_j
            for s in ("early", "markers", "user", "assistant")
        ]
    return values, sites


def compare(x):
    orig, cut, only = x["restore"], x["cut"], x["only"]
    single = x["six"]
    joint = x["both"]
    cut7 = joint - x["both7"]
    cut6 = joint - x["both6"]
    cut_both = joint - x["bothOff"]
    summed = orig + single
    summed[3:] -= orig[3:]
    return [
        orig,
        orig - cut,
        0.5 * orig - cut,
        only,
        only - 0.5 * orig,
        *(
            x[e] - cut
            for e in (
                "lower",
                "peer",
                "shift",
                "scaled",
                "alignedPeer",
                "alignedShift",
                "orthogonal",
                "alignedOrthogonal",
            )
        ),
        orig - x["near"],
        x["far"] - x["near"],
        x["alignedFar"] - x["near"],
        single,
        single - x["sixOff"],
        joint,
        joint - orig,
        joint - single,
        joint - summed,
        cut7,
        cut6,
        cut_both - cut6,
        cut_both - cut7,
        cut_both - 0.5 * joint,
        cut_both - (cut7 + cut6),
    ]


def check_events(y, stage):
    original = win(y["native"])

    def wins(e, c):
        return win(y[p.arm(e, *c)])

    for e in p.STATES:
        a, b, c = [
            wins(e, s)
            for s in ((0, "none", "none"), (1, "all", "all"), (1, "all", "no_late"))
        ]
        row = stage["events"][e]
        for label, prev, nxt in (("native", original, a), ("swap", a, b)):
            assert [row[label][k] for k in ("wins", "lost", "gained")] == [
                nxt.sum(),
                (prev & ~nxt).sum(),
                (~prev & nxt).sum(),
            ]
        assert row["recovered"] == (a & ~b & c).sum()
        assert row["newLoss"] == (a & b & ~c).sum()
    for label, arms, corner in (
        ("weight", ("bothOff", "sixOff", "cut"), (0, "none", "none")),
        ("swap", ("both", "six", "restore"), (1, "all", "all")),
    ):
        events = stage["lossSets"][label]
        for i in range(8):
            a = original.copy()
            for e, missing in zip(arms, format(i, "03b"), strict=True):
                a &= wins(e, corner) == (missing == "0")
            assert events[str(i)] == a.sum()
    lost = original & ~wins("restore", (1, "all", "all"))
    both, single, user = [
        wins("restore", (1, "all", s)) for s in ("no_late", "no_assistant", "no_user")
    ]
    assert stage["lossSets"]["repair"] == {
        "common": int((lost & both & single).sum()),
        "pairOnly": int((lost & both & ~single).sum()),
        "singleOnly": int((lost & ~both & single).sum()),
        "neither": int((lost & ~both & ~single).sum()),
        "user": int((lost & user).sum()),
    }


def exact(d):
    pos, neg = (d > 0).sum(), (d < 0).sum()
    n = int(pos + neg)
    prob = sum(comb(n, i) for i in range(int(neg) + 1)) / 2**n
    ok = (
        prob < 0.025 / 524288
        and d.mean() > 0
        and np.sign(d).reshape(4, 24).sum(1).min() > 0
    )
    return prob, bool(ok)


def test_known_three_factor_effect():
    y = {k: np.zeros((4, 8)) for k in p.NAMES}
    y[p.arm("restore", 1, "all", "late")][:, 0] = -7
    y[p.arm("restore", 1, "all", "all")][:, 0] = -8
    values, sites = raw_effects(y)
    assert (values["restore"][:3] == np.array([[7], [8], [8]])).all()
    assert (sites["putSite"][1] == 3).all()
    assert exact(np.zeros(96)) == (1, False)


@pytest.mark.skipif(
    not (p.ROOT / "pivot-concord.json").exists(), reason="private measurements"
)
def test_exact_tests_transitions_and_uncertainty_from_original_scores():
    doc = json.loads((p.ROOT / "pivot-concord.json").read_bytes())
    jobs, meta = verify.load()
    assert all(doc[k] == v for k, v in meta.items() if k != "weights")
    assert doc["weights"]["operators"] == meta["weights"]["operators"]
    assert np.allclose(
        doc["weights"]["cos2"], meta["weights"]["cos2"], rtol=1e-9, atol=1e-11
    )
    count = 0
    panel = defaultdict(list)
    for ix, row in enumerate(doc["rows"]):
        i, z = divmod(ix, 2)
        assert (row["row"], row["placement"]) == (i, z)
        matches = {}
        for k in p.MATCHES:
            d = np.array([g[i]["matched"][k] for g in jobs])[:, :, z::2, :].reshape(
                -1, 3
            )
            ok = (
                (d[:, 0] > 0)
                & (d[:, 1] > 0)
                & (d[:, 2] >= d[:, 0] * 0.95)
                & (d[:, 2] <= d[:, 0] * 1.05)
            )
            assert row["dose"][k]["failed"] == int((~ok).sum())
            matches[k] = bool(ok.all())
        for stage in ("live", "fixed"):
            record = row[stage]

            def read(k, index=i, z=z, stage=stage):
                return np.stack([g[index][stage][k] for g in jobs], axis=1)[
                    z::2
                ].reshape(96, 8)

            y = {k: read(k) for k in p.NAMES}
            ready = eligible(y["native"]) and eligible(read("native", i ^ 1))
            assert row["eligible"] == ready
            check_events(y, record)
            values, site = raw_effects(y)
            tests = {k: dict(zip(p.SOURCES, d, strict=True)) for k, d in site.items()}
            series = {
                k + ".value." + e: v[n]
                for e, v in values.items()
                for n, k in enumerate(p.EFFECTS)
            }
            for name, vector in zip(p.CONTRASTS, compare(values), strict=True):
                for k, d in zip(p.EFFECTS, vector, strict=True):
                    tests.setdefault(k, {})[name] = d
            for k, data in tests.items():
                for name, d in data.items():
                    test = record["checks"][k]["tests"][name]
                    key = k + ("." if k in site else ".contrast.") + name
                    series[key] = d
                    match = {
                        "matchedPeer": "alignedPeer",
                        "matchedShift": "alignedShift",
                        "matchedResidual": "alignedOrthogonal",
                        "matchedNearFar": "alignedFar",
                    }.get(name)
                    for direction, vec in (("positive", d), ("negative", -d)):
                        prob, ok = exact(vec)
                        assert test[direction]["p"] == pytest.approx(
                            prob, rel=1e-9, abs=0
                        )
                        assert test[direction]["passed"] == bool(
                            ok and ready and matches.get(match, True)
                        )
                        count += 1
            assert set(series) == set(record["means"])
            for key, v in series.items():
                assert record["means"][key] == pytest.approx(
                    v.mean(), rel=1e-9, abs=1e-9
                )
                panel[(row["context"], stage, key)].append(v)
    assert count == doc["tails"] == 29184
    rng = np.random.default_rng(778673)
    trials = np.hstack(
        [rng.multinomial(96, [1 / 96] * 96, size=10000) for _ in range(2)]
    )
    for (c, stage, key), values in panel.items():
        avg = np.stack(values).reshape(2, 8, 96).mean(axis=1).reshape(-1)
        low, mid, high = doc["summary"][c][stage]["ci"][key]
        assert mid == pytest.approx(avg.mean(), abs=1e-9, rel=1e-9)
        assert np.allclose(
            [low, high],
            np.quantile(trials @ avg / 192, [0.025, 0.975]),
            rtol=1e-9,
            atol=1e-9,
        )
