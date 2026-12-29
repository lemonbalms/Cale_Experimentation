"""Descriptive finite differences on the measured 23-output L,J,R cube."""

import json

import numpy as np

from experiments.cale import lab_plan
from experiments.cale import span_data as data
from experiments.cale import span_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

RULES = {
    "scope": "Secondary descriptive analysis specified during the second shard, after scores were saved for seed 280350. Does not change any registered gate or confer significance.",
    "question": "Is a different winner merely a threshold effect under additive logits? Do pairwise differences suffice to predict the four-way decision when the three sets are jointly changed?",
    "inputs": "Use the 8 measured sets with digits held at the receiver. For slots 1 and 2 separately and AB/BA receivers separately, show the 384 scores per arm in a cohort as paired summaries. Keep ties as a fifth outcome. Count a strict win only if a unique candidate also wins in the measurement.",
    "predictions": "Predict LJR scores for A through D before reading the LJR arm with (a) intercept plus singleton effects and (b) those terms plus measured pair interactions. Show per-row strongest letter, disagreement, and mean absolute error on peer minus original. Compare to measured LJR and separately count LJR vs the original complete peer with digits changed too.",
    "identity": "The error actual minus pairwise equals the three-way mixed difference. Report its signed mean, mean absolute value and all four 24-list means. Split the change in the L effect from adding J and R equally over the two insertion orders. No resampling tests or causal uniqueness claim.",
}


def estimates(z):
    check(set(z) == {"base", "l", "j", "r", "lj", "lr", "jr"}, "forbid joint outcome")
    a = z["base"]
    singles = {k: z[k] - a for k in "ljr"}
    first = a + sum(singles.values())
    pairs = {k: z[k] - a - singles[k[0]] - singles[k[1]] for k in ("lj", "lr", "jr")}
    return first, first + sum(pairs.values()), pairs


def moments(x):
    check(x.shape == (384,) and np.isfinite(x).all(), "panel shape")
    return {
        "mean": float(x.mean()),
        "absolute": float(abs(x).mean()),
        "panels": x.reshape(4, 96).mean(1).tolist(),
        "positive": int((x > 0).sum()),
        "negative": int((x < 0).sum()),
    }


def measure(z, original, peer):
    check(len(original) == len(peer) == 384 and np.all(original != peer), "bad target")

    def gap(v):
        return v[np.arange(384), peer] - v[np.arange(384), original]

    first, second, pairs = estimates(
        {k: z[k] for k in ("base", "l", "j", "r", "lj", "lr", "jr")}
    )
    observed = z["ljr"]
    actual = WIN(observed)
    triple = (
        (observed - z["jr"])
        - (z["lj"] - z["j"])
        - (z["lr"] - z["r"])
        + (z["l"] - z["base"])
    )
    check(np.array_equal(observed - second, triple), "three-way identity")
    interaction = gap((observed - z["jr"]) - (z["l"] - z["base"]))
    contributions = {cut: gap(pairs["l" + cut] + triple / 2) for cut in ("j", "r")}
    check(np.array_equal(sum(contributions.values()), interaction), "order average")

    def prediction(v):
        winners = WIN(v)
        return {
            "peer": int((winners == peer).sum()),
            "same_unique": int(((winners == actual) & (actual != 4)).sum()),
            "ties": int((winners == 4).sum()),
            "joint_peer_missed": int(((actual == peer) & (winners != peer)).sum()),
            "error": moments(gap(observed - v)),
        }

    return {
        "additive": prediction(first),
        "pairwise": prediction(second),
        "measured": {
            "peer": int((actual == peer).sum()),
            "ties": int((actual == 4).sum()),
            "different_from_full": int((actual != WIN(z["full"])).sum()),
        },
        "pair_terms": {k: moments(gap(v)) for k, v in pairs.items()},
        "three_way": moments(gap(triple)),
        "total_context": moments(interaction),
        "context_by_order": {k: moments(v) for k, v in contributions.items()},
    }


def study(root, group):
    rows, raw, checks = zip(
        *(data.half(root, s) for s in p.COHORTS[group]), strict=True
    )
    rows = rows[0] + rows[1]
    y = np.array([r["prompt_gold"] for r in rows])
    table = dict(zip(p.KEYS, np.concatenate(raw, axis=1), strict=True))
    out = {"sources": lab_plan.digest(checks)}
    for mode, suffix in (("live", ""), ("fixed", ".fixed")):
        out[mode] = {}
        for slot in (0, 1):
            for bit, order in enumerate(("AB", "BA")):
                ix = np.array(
                    [
                        i
                        for i, r in enumerate(rows)
                        if r["slot"] == slot and r["mask"] % 2 == bit
                    ]
                )
                check(
                    len(ix) == 384 and np.all(np.bincount(ix // 32) == 4),
                    "missing cells",
                )
                z = {k: table[k + suffix][ix] for k in p.CUBE}
                z["base"] = table["base"][ix]
                out[mode][str(slot + 1) + "-" + order] = measure(z, y[ix], y[ix ^ 1])
    return out


def report(root=p.ROOT):
    data.gate(root)
    return {"rules": RULES, "cohorts": {g: study(root, g) for g in p.COHORTS}}


if __name__ == "__main__":
    print(json.dumps(report(), allow_nan=False, indent=2))
