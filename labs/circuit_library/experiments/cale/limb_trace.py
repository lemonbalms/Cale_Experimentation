"""230. Exploratory reuse of 24 lists per cohort. Sweep the U to suffix boundary."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import limb_plan as p
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

PANELS = {280439: "limb-230a", 280442: "limb-230b"}
LAYERS = tuple(range(25, 40))
MODES = ("until", "after", "only", "skip")
KEYS = (
    "l",
    "u1",
    "undo.l",
    "undo.u1",
    *(f"{key}.{i}" for i in LAYERS for key in MODES),
)
RULES = {
    "design": "Exploratory localization. First balanced 24 lists of 228a and 229a only. These repeat old lists. No pooling, selection of individual successes, formal decision or claim of independent confirmation.",
    "source": "Start with L (l) versus R alone at U (u1) on L at output 24. Require exact match to both endpoint scores in 228 or 229. Follow all 15 layers to final readout.",
    "until": "At output i revert U to l, preserving the suffix. The intervention permits information to cross from U up to and including i.",
    "after": "At output i retain U from u1 on l, resetting the suffix. Permit crossing strictly after i.",
    "only": "Advance after(i-1) one layer. Reset U to l at output i. The suffix can have seen U in this layer only.",
    "skip": "Advance until(i-1) one layer. Restore U to u1 at output i. The suffix can have seen U in every layer except i.",
    "verification": "Check full tensor restoration when splicing back. Require the computed prefixes through U to agree exactly with the corresponding endpoint at every crossing. Carry two reset-and-restored copies through all layers and compare all four scores. Confirm limiting cases at 25 and 39.",
    "interpretation": "Report separate descriptive curves of target wins and target margins and per-list results. A single layer capable of transmitting need not be necessary. Later layers can still compute on the changed suffix. These are activation interventions, not weight edits.",
    "labels": KEYS,
    "panels": PANELS,
}


def inspect(seed, root):
    report = preflight.read(root / "limb-report.json")
    results = [None] * 24
    hashes = {}
    for job in range(3):
        name = f"{PANELS[seed]}/trace-{job}.json"
        r = preflight.read(root / name)
        hashes[name] = lab_plan.digest(r)
        orig = f"{p.SEEDS[seed]}/edit-{job}.json"
        raw = preflight.read(root / orig)
        blocks = list(range(job, 24, 3))
        check(
            r["seed"] == seed
            and r["job"] == job
            and r["blocks"] == blocks
            and r["rules"] == lab_plan.digest(RULES)
            and r["reference"] == lab_plan.digest(raw) == report["hashes"][orig],
            "identity",
        )
        for i, z in zip(blocks, r["scores"], strict=True):
            check(set(z) == set(KEYS), "arms")
            v = np.array(list(z.values()))
            check(v.shape == (len(KEYS), 4) and np.isfinite(v).all(), "scores")
            expected = raw["results"][raw["blocks"].index(i)]["scores"]
            for k in ("l", "u1"):
                check(z["undo." + k] == z[k] == expected[k], "restore")
            for a, b in (
                ("only.25", "until.25"),
                ("skip.25", "after.25"),
                ("until.39", "u1"),
                ("after.39", "l"),
                ("only.39", "after.38"),
                ("skip.39", "until.38"),
            ):
                check(z[a] == z[b], "terminal checks")
            results[i] = z
    return results, hashes


def summarize(results, y):
    z = {k: np.array([r[k] for r in results]) for k in KEYS}

    def measure(k):
        left, right = (strength(z[k], y[:, j]) for j in (0, 1))
        return {
            "old": int((left["choice"] > 0).sum()),
            "new": int((right["choice"] > 0).sum()),
            "margin": round(float(right["margin"].mean()), 8),
            "tie": int((right["win"] == 4).sum()),
        }

    return {k: measure(k) for k in KEYS}


def main(root):
    groups = {}
    hashes = {}
    for seed, label in PANELS.items():
        results, files = inspect(seed, root)
        y = np.array([v["prompt_gold"] for v in p.generate(seed)]).reshape(48, 4)[:24]
        groups[label] = summarize(results, y)
        hashes.update(files)
    return {"hashes": hashes, "rules": lab_plan.digest(RULES), "groups": groups}


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), indent=2, allow_nan=False))
