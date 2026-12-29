"""Verify sample identities and every end-state replay before interpreting edits."""

import json

import numpy as np

from experiments.cale import lab_plan, limb_audit, preflight, spacing_data
from experiments.cale import limb_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength


def load(root, phase):
    check(phase in ("base", "edit"), "phase")
    out, hashes = {}, {}
    for seed, name in p.SEEDS.items():
        c = p.inputs()[str(seed)]
        check(c == p.contract(seed, p.generate(seed), c["input"]), "input")
        rows = [None] * 48
        for j in range(3):
            path = f"{name}/{phase}-{j}.json"
            raw = preflight.read(root / path)
            hashes[path] = lab_plan.digest(raw)
            ids = list(range(j, 48, 3))
            check(
                raw["seed"] == seed
                and raw["job"] == j
                and raw["phase"] == phase
                and raw["input"] == lab_plan.digest(c)
                and raw["blocks"] == ids,
                "identity",
            )
            for k, r in zip(ids, raw["results"], strict=True):
                check(
                    len(r["prefix"]) == 4
                    and all(type(i) is int and 0 <= i < 1 << 40 for i in r["prefix"]),
                    "prefix masks",
                )
                names = p.INPUTS if phase == "base" else p.ARMS
                check(set(r["scores"]) == set(names), "arms")
                z = np.array(list(r["scores"].values()))
                check(z.shape == (len(names), 4) and np.isfinite(z).all(), "scores")
                rows[k] = r
        out[seed] = rows
    return out, hashes


def group(data, g):
    rows = [r for s in p.COHORTS[g] for r in data[s]]
    y = np.array(
        [r["prompt_gold"] for s in p.COHORTS[g] for r in p.generate(s)]
    ).reshape(96, 4)
    check(
        np.array_equal(y[:, 0], y[:, 3])
        and np.array_equal(y[:, 1], y[:, 2])
        and np.all(y[:, 0] < y[:, 1]),
        "targets",
    )
    z = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    return rows, y, z


def grade(rows, y, z):
    correct = []
    terms = {}
    for j, key in enumerate(p.INPUTS):
        t = strength(z[key], y[:, j])
        correct.append(t["choice"] > 0)
        for metric in ("choice", "margin"):
            terms[key + "." + metric] = t[metric]
    counts = [int(x.sum()) for x in correct]
    pairs = [int((correct[i] & correct[j]).sum()) for i, j, n in p.PREFIXES]
    tests = spacing_data.tests(terms)
    prefixes = (np.array([r["prefix"] for r in rows]) == 0).sum(0).tolist()
    return {
        "counts": counts,
        "pairs": pairs,
        "tests": tests,
        "prefix": prefixes,
        "pass": min(counts) >= 72
        and min(pairs) >= 64
        and min(prefixes) == 96
        and all(r["pass"] for r in tests.values()),
    }


def replay(r, prior):
    z = r["scores"]
    check(
        r["prefix"] == prior["prefix"] == [0] * 4
        and all(z[k] == prior["scores"][k] for k in p.INPUTS),
        "native replay",
    )
    for a, b in (
        ("l", "u0"),
        ("plus", "t31"),
        ("pass.undo", "l"),
        ("cut.undo", "plus"),
        ("late.on", "t0"),
        ("late.off", "u31"),
        ("late.reset", "l"),
        ("late.rescue", "plus"),
    ):
        check(z[a] == z[b], "control replay " + a)


def main(root):
    probe = limb_audit.main(root)
    check(lab_plan.digest(probe) == p.PROBE and probe["eligible"], "reference")
    data, hashes = load(root, "base")
    groups = {g: grade(*group(data, g)) for g in p.COHORTS}
    return {
        "groups": groups,
        "hashes": hashes,
        "eligible": all(v["pass"] for v in groups.values()),
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
