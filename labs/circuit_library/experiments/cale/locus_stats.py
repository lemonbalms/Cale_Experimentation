"""Paired, pre-specified contrasts for the two independent 96-list cohorts."""

import numpy as np

from experiments.cale import locus_plan as p
from experiments.cale import readmap, trio_stats
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def weight_vectors(metric):
    swing, joint, wins, gaps = metric
    return np.stack(
        [
            joint.astype(int),
            swing,
            wins[:2].sum(0),
            gaps[:2].mean(0),
            wins[2:].sum(0),
            gaps[2:].mean(0),
        ]
    )


def weight_tests(terms, z):
    # Accuracy metrics use the SUM of two wins, keeping exact integer tails.
    def contrast(tag, delta, *, strong=False, slots=False):
        j, s, c, m, c2, m2 = delta
        terms[tag + ".joint"] = (j, 0.50 if strong else 0)
        terms[tag + ".swing.margin"] = (s, 8 if strong else 0)
        terms[tag + ".native"] = (c, 0)
        terms[tag + ".native.margin"] = (m, 0)
        if slots:
            terms[tag + ".slots"] = (c - c2, 0)
            terms[tag + ".slots.margin"] = (m - m2, 0)

    clean, erased = z["clean"], z["erase.all"]
    for ref in ("clean", "sham1.all", "sham2.all"):
        contrast("physical." + ref, z[ref] - erased, strong=True, slots=True)
    terms["second.choice"] = (erased[4] - clean[4], -0.20)
    terms["second.margin"] = (erased[5] - clean[5], -1.0)
    for mode in ("only", "keep"):
        # Restore effects are measured relative to each edit's OWN erased matrix.
        def change(kind, site, mode=mode):
            v = z[f"{kind}.{mode}{site}"]
            return clean - v if mode == "only" else v - z[kind + ".all"]

        effect = change("erase", p.U)
        contrast(mode + ".base", effect)
        contrast(mode + ".other", effect - change("erase", p.OTHER), slots=True)
        for sham in ("sham1", "sham2"):
            contrast(mode + "." + sham, effect - change(sham, p.U))
        target = erased if mode == "only" else clean
        error = np.abs(z["erase." + mode + "55"] - target)
        terms["match." + mode + ".joint"] = (-error[0], -0.1)
        terms["match." + mode + ".swing.margin"] = (-error[1], -2.0)


def key_tests(terms, mode, z):
    def contrast(tag, larger, smaller):
        for metric in ("choice", "margin"):
            x, y = z[larger][metric], z[smaller][metric]
            scale = 2 if metric == "choice" else 1
            terms[f"{mode}.{tag}.{metric}"] = ((x - y) / scale, 0)

    for k in p.COMPONENTS:
        for suffix, other in (
            ("value", "value"),
            ("plus", k + "+"),
            ("minus", k + "-"),
        ):
            contrast(k + "." + suffix, k, other)
    contrast("key_larger", "key", "interaction")
    contrast("interaction_larger", "interaction", "key")


def key_metrics(rows, y, mode):
    col = 1 if mode == "pass" else 0
    z = {
        k: strength(np.asarray([r["paths"][mode][k] for r in rows]), y[:, col])
        for k in p.PATHS
    }
    scores = {}
    base = z["value"]["choice"] > 0
    for k, q in z.items():
        wins = q["choice"] > 0
        scores[k] = {
            "wins": int(wins.sum()),
            "margin": round(float(q["margin"].mean()), 8),
            "gain": (np.flatnonzero(wins & ~base) + 1).tolist(),
            "loss": (np.flatnonzero(base & ~wins) + 1).tolist(),
        }
    return z, scores


def grade(rows, y):
    arms = [r["weights"] for r in rows]
    vectors = {k: weight_vectors(readmap.measure(arms, y, k)) for k in p.WEIGHTS}
    ref = readmap.measure(arms, y, "clean")
    table = {k: readmap.summarize(arms, y, k, ref) for k in p.WEIGHTS}
    terms = {}
    weight_tests(terms, vectors)
    directions = {}
    for mode in p.MODES:
        z, directions[mode] = key_metrics(rows, y, mode)
        key_tests(terms, mode, z)
    check(len(terms) == 104 and 16 + 2 * len(terms) <= p.RULES["budget"], "hypotheses")
    tests = trio_stats.evaluate(terms)
    verdict = {}
    for name in (
        "physical",
        "second",
        "only",
        "keep",
        "match.only",
        "match.keep",
        *(
            f"{m}.{s}"
            for m in p.MODES
            for s in (*p.COMPONENTS, "key_larger", "interaction_larger")
        ),
    ):
        items = [v["pass"] for k, v in tests.items() if k.startswith(name + ".")]
        check(items, "empty family")
        verdict[name] = all(items)
    return {
        "effects": table,
        "directions": directions,
        "tests": tests,
        "verdict": verdict,
    }
