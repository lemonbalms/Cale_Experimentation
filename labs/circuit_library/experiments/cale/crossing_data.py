"""Check all inputs before a paired intervention and bind scores to their cohorts."""

import json

import numpy as np

from experiments.cale import crossing_plan as p
from experiments.cale import lab_plan, preflight, trio_stats
from experiments.cale.causal_stats import check
from experiments.cale.recombine_data import strength

INPUT = "33bd78c3812067c306de98861e02defb513681ea9fc8d3d74cd2f3dfb7552c72"


def tags(phase):
    check(phase in ("full", "position"), "intervention phase")
    where = p.POSITIONS[:1] if phase == "full" else p.POSITIONS[1:]
    return ["clean", *(f"{w}.{k}.{s}" for w in p.MAPS for k in p.EDITS for s in where)]


def inputs():
    obj = preflight.read(p.ROOT / "crossing-inputs.json")
    check(lab_plan.digest(obj) == INPUT, "changed manifest")
    return obj


def record(root, seed, job, phase, info):
    path = f"{p.SEEDS[seed]}/{phase}-{job}.json"
    r = preflight.read(root / path)
    check(
        r["seed"] == seed
        and r["phase"] == phase
        and r["job"] == job
        and r["input"] == lab_plan.digest(info)
        and r["blocks"] == list(range(job, 48, 3)),
        "shard identity",
    )
    return r["results"], {path: lab_plan.digest(r)}


def scores(z, n):
    a = np.asarray(z)
    check(a.shape == (n, 4) and np.isfinite(a).all(), "score shape")


def baseline(root):
    out, hashes = {}, {}
    for seed in p.SEEDS:
        info = inputs()[str(seed)]
        groups = p.generate(seed)
        check(info == p.contract(seed, groups, info["input"]), "rows changed")
        out[seed] = [None] * 48
        for j in range(3):
            rec, h = record(root, seed, j, "base", info)
            hashes.update(h)
            check(
                rec["checked_layers"] == 40 and len(rec["clean"]) == 16,
                "prefix or shard",
            )
            for group, row in zip(groups[j::3], rec["clean"], strict=True):
                scores(row, len(group))
            out[seed][j::3] = rec["clean"]
    return out, hashes


def gate(z, y):
    check(z.shape == (96, 4, 4) and y.shape == (96, 4), "panel")
    obs = strength(z, y)
    wins = obs["choice"] > 0
    total = wins.sum(0).tolist()
    pairs = [int((wins[:, a] & wins[:, b]).sum()) for a, b, _ in p.old.PREFIXES]
    stats = trio_stats.evaluate(
        {f"{j}.{m}": (obs[m][:, j], 0) for m in ("choice", "margin") for j in range(4)}
    )
    ok = (
        min(total) >= 72 and min(pairs) >= 64 and all(t["pass"] for t in stats.values())
    )
    return {"pass": ok, "counts": total, "pairs": pairs, "tests": stats}


def panel(rows, group):
    paired = [
        (r, z)
        for s in p.GROUPS[group]
        for r, z in zip(p.generate(s), rows[s], strict=True)
    ]

    def take(matched):
        indices = [p.matched(r) if matched else range(4) for r, z in paired]
        z = np.array(
            [
                [scores[j] for j in ix]
                for (_, scores), ix in zip(paired, indices, strict=True)
            ]
        )
        y = np.array(
            [
                [r[j]["prompt_gold"] for j in ix]
                for (r, _), ix in zip(paired, indices, strict=True)
            ]
        )
        return gate(z, y)

    all_wins = sum(
        int(
            (
                strength(np.array(z), np.array([x["prompt_gold"] for x in r]))["choice"]
                > 0
            ).sum()
        )
        for r, z in paired
    )
    return {
        "original": take(False),
        "matched": take(True),
        "all_correct": all_wins,
        "total": sum(len(r) for r, _ in paired),
    }


def main(root):
    p.history()
    rows, hashes = baseline(root)
    groups = {g: panel(rows, g) for g in p.GROUPS}
    return {
        "hashes": hashes,
        "inputs": INPUT,
        "groups": groups,
        "eligible": all(
            g[k]["pass"] for g in groups.values() for k in ("original", "matched")
        ),
    }


if __name__ == "__main__":
    print(json.dumps(main(p.ROOT), allow_nan=False, indent=2))
