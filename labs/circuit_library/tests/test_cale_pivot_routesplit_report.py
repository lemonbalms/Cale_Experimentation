"""Recompute score, route and choice comparisons without the reduction pipeline."""

import json
from itertools import pairwise
from math import comb

import numpy as np
import pytest

from experiments.cale import pivot_routesplit_view as view

r = view.r
p = r.p


def test_expert_membership_rank_and_weight_are_separate():
    z = np.zeros((1, 4, 8, 2))
    z[..., 0] = np.arange(8)
    a = z.copy()
    a[:, 1, 0, 0] = 9
    a[:, 2, :2, 0] = [1, 0]
    a[:, 3, :, 1] = 0.125
    keys = r.transitions({"h": z, "low": a}, ["low"], "h")
    assert [np.flatnonzero(x).tolist() for x in keys] == [[1], [1, 2], [3]]


def test_weight_change_counts_remain_distinct_from_weight_error():
    sample = np.zeros((3, 768, 14))
    sample[..., 0] = sample[..., 5] = 2
    sample[..., 6] = 1
    sample[..., 8] = 1
    z = np.zeros((3, 768, 8, 2))
    z[..., 0] = np.arange(8)
    routes = {k: z.copy() for k in r.v.KEYS}
    routes["heads"][:, :2, :, 1] = 0.125
    result = r.behavior(dict.fromkeys(p.ARMS, sample), routes)
    groups = result["stages"]["heads"]["groups"]
    assert groups["all"]["weightChanges"] == [6, 2]
    assert groups["all"]["weights"] == 0
    assert groups["changed"]["weights"] is None


def test_tied_weights_allowed_but_indices_unique():
    z = {
        "ids": [list(range(8)) for _ in range(64)],
        "weights": [[0.125] * 8 for _ in range(64)],
    }
    sample = {"routers": dict.fromkeys(r.v.KEYS, z)}
    assert r.v.routing(sample).shape == (len(r.v.KEYS), 64, 8, 2)
    z["ids"][31][3] = 0
    with pytest.raises(ValueError):
        r.v.routing(sample)


def test_closed_loop_reduces_on_synthetic_routes():
    g = np.random.default_rng(19)
    z = {k: g.normal(size=768) for k in p.ARMS}
    z["high.p2"] = z["clean.p2"]
    for rule in p.RULES:
        z[rule + ".fixed"] = z[rule + ".mix"]
    data = r.score(z, np.ones((1, 768)))
    assert data["D"]["p2"]["value"] == 1
    assert "p2" in data["passed"] and "heads.fixed>expert@mix" in data["passed"]
    assert audit(data, z) == 64


def check_tail(t, d):
    # The tail denominator can be 2**768, beyond fixed-width NumPy integers.
    k, n = int(np.count_nonzero(d > 0)), int(np.count_nonzero(d))
    prob = sum(comb(n, j) for j in range(n - k + 1)) / 2**n
    assert (t["positive"], t["negative"]) == (k, n - k)
    assert t["p"] == pytest.approx(prob, rel=1e-9, abs=0)
    blocks = d.reshape(8, 96).mean(1)
    np.testing.assert_allclose(blocks, t["means"], atol=1e-10)
    assert t["pass"] == bool(min(blocks) > 0 and prob < 0.025 / 65536)


def audit(doc, z):
    t = doc["tests"]
    seen = set()

    def verify(k, a):
        seen.add(k)
        check_tail(t[k], a)

    original = (z["15"] - z["native"]) ** 2
    cut = {k: (z["high." + k] - z["clean." + k]) ** 2 for k in p.PAIRS}
    for k, v in cut.items():
        assert doc["D"][k]["value"] == pytest.approx(
            1 - v.sum() / original.sum(), abs=1e-9
        )
        if k != "p2":
            verify("p2>" + k, v - cut["p2"])
    verify("p2", original - 2 * cut["p2"])
    baseline = (z["1"] - z["15"]) ** 2
    for label in p.RULES:
        pref = label + "."
        y = {k.removeprefix(pref): x for k, x in z.items() if k.startswith(pref)}
        err = {k: (v - z["15"]) ** 2 for k, v in y.items()}
        for key, v in err.items():
            assert doc["R"][pref + key]["value"] == pytest.approx(
                1 - v.sum() / baseline.sum(), abs=1e-9
            )
            verify(pref + key, baseline - 2 * v)
        for a, b in [*pairwise(p.STAGES), ("pre", "exit"), ("fixed", "expert")]:
            verify(
                pref + a + ">" + b + ("@15" if a == "fixed" else ""), err[b] - err[a]
            )
        for a, b in (
            ("fixed", "expert"),
            ("ids", "expert"),
            ("weights", "expert"),
            ("fixed", "ids"),
            ("fixed", "weights"),
        ):
            verify(
                pref + a + ">" + b + "@mix",
                (y[b] - y["mix"]) ** 2 - (y[a] - y["mix"]) ** 2,
            )
        verify(
            pref + "fixed1@mix1",
            (y["expert"] - y["mix"]) ** 2 - (y["fixed1"] - y["mix1"]) ** 2,
        )
    assert set(t) == seen and doc["passed"] == sorted(
        k for k, x in t.items() if x["pass"]
    )
    return len(t)


def check_conditional_errors(routes, correct, report, rule, bank):
    # Count inputs by inspecting their eight raw (id, weight) pairs, without
    # using the reporter's transition classifier or shard alignment.
    masks = {
        k: np.zeros_like(correct)
        for k in ("changed", "reordered", "same", "weightChanges")
    }
    for j, a in enumerate(routes):
        for i, row in enumerate(a):
            if not correct[j, i]:
                continue
            ids, weights = row[rule]
            swaps = [row[k] for k in p.RULES[rule]]
            changed = any(set(z) != set(ids) for z, _ in swaps)
            reordered = any(z != ids for z, _ in swaps)
            label = "changed" if changed else "reordered" if reordered else "same"
            masks[label][j, i] = True
            masks["weightChanges"][j, i] = any(w != weights for _, w in swaps)
    rates = masks.pop("weightChanges")
    masks["all"] = correct

    def counts(mask):
        return [mask.sum(), mask.any(0).sum()]

    def gap(k):
        values = bank[rule + "." + k]
        return values[..., 9] - values[..., 0]

    for k, mask in masks.items():
        group = report[k]
        assert group["rows"] == counts(mask)
        assert group["weightChanges"] == counts(mask & rates)
        for site in ("expert", "ids", "weights", "fixed", "fixed1"):
            base = "mix1" if site == "fixed1" else "mix"
            delta = np.abs(gap(site) - gap(base))[mask]
            if len(delta):
                # Summaries serialize floating values to 11 significant digits.
                assert group[site] == float(format(delta.mean(), ".11g"))
            else:
                assert group[site] is None


def read():
    routes = [[None] * 768 for _ in range(9)]
    a = np.full((9, len(p.ARMS), 768, 14), np.nan)
    for j in range(3):
        sample = json.loads((p.ROOT / f"pivot-811/chain-{j}.json").read_bytes())
        for i, row in enumerate(sample["rows"][1:37]):
            panel, role = divmod(i, 9)
            a[role, :, 192 * panel + j : 192 * (panel + 1) : 3] = row["scores"]
            for t in range(64):
                routes[role][192 * panel + j + 3 * t] = {
                    k: (z["ids"][t], z["weights"][t]) for k, z in row["routers"].items()
                }
    assert np.isfinite(a).all()
    return a, routes


def test_independent_raw_arithmetic():
    file = p.ROOT / "pivot-routesplit.json"
    if not file.exists():
        pytest.skip("requires private measurements")
    doc = json.loads(file.read_bytes())
    raw, routes = read()
    n = 0

    def wins(y):
        return y[..., 0] > y[..., 6]

    def chooses(y):
        return (y[..., 3] == 32) & (y[..., 5] > y[..., 6])

    for i, lang in enumerate(("ko", "ko2", "en")):
        q = doc["results"][lang]
        b = dict(zip(p.ARMS, raw[3 * i : 3 * i + 3].swapaxes(0, 1), strict=True))
        for j, c in enumerate(q["cells"]):
            for name, m in c["metrics"].items():
                z = {
                    k: y[j, :, 9] - y[j, :, 0]
                    if name == "gold"
                    else 3 * y[j, :, 9] - y[j, :, 10:13].sum(-1)
                    for k, y in b.items()
                }
                n += audit(m, z)
        correct = wins(b["native"])
        lost = correct & chooses(b["15"])
        h = q["behavior"]
        assert h["cases"] == [lost.sum(), lost.any(0).sum()]
        for k in p.PAIRS:
            lesions = h["heads"][k]
            rescued = lost & wins(b["high." + k])
            damage = correct & wins(b["15"]) & ~wins(b["high." + k])
            assert lesions["new"] == [damage.sum(), damage.any(0).sum()]
            dropped = correct & ~wins(b["clean." + k])
            assert lesions["cleanLoss"] == [dropped.sum(), dropped.any(0).sum()]
            assert lesions["rescued"] == [rescued.sum(), rescued.any(0).sum()]
            assert (
                lesions["worst"]
                == (correct & ~wins(b["clean." + k])).reshape(-1, 96).sum(1).max()
            )
            if k != "p2":
                check_tail(
                    h["tests"][k], (lost & wins(b["high.p2"])).sum(0) - rescued.sum(0)
                )
                n += 1
        for key, rec in h["stages"].items():
            for site, result in rec["rows"].items():
                predicted = correct & chooses(b[key + "." + site])
                assert result["A"] == [
                    lost.sum(),
                    (predicted & lost).sum(),
                    (predicted & ~lost).sum(),
                    (lost & ~predicted).sum(),
                ]
            groups = rec["groups"]
            check_conditional_errors(routes[3 * i : 3 * i + 3], correct, groups, key, b)
            assert (
                sum(groups[k]["rows"][0] for k in ("changed", "reordered", "same"))
                == correct.sum()
            )
    assert n == doc["tests"] == 1197
    assert view.tabulate(doc) == (p.ROOT / "PIVOT_ROUTESPLIT_TABLES.md").read_text()


def test_standalone_summary_lists_controls_and_stages():
    d = (p.ROOT / "PIVOT_ROUTESPLIT_TABLES.md").read_text()
    for key in p.PAIRS:
        assert d.count(f"\n| {key} |") == 3
    for name in view.RULE.values():
        for stage in view.SITE.values():
            assert d.count(f"\n| {name} | {stage} |") == 3
