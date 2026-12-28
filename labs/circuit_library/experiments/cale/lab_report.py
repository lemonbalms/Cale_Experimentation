"""Reconcile paired trials and compute cluster-resampled accuracy differences."""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.cale import full, preflight
from experiments.cale import lab_plan as plan


def load(root, phase):
    rows = plan.check(root)
    fixed = phase == "fixed"
    spec = preflight.read(root / ("plan.json" if fixed else "adaptive.json"))
    names = plan.RULES["fixed"] if fixed else spec["conditions"]
    records = {name: {} for name in names}
    times = []
    for shard in range(3):
        part = preflight.read(root / f"{phase}-{shard}.json")
        if part["plan"] != plan.digest(spec) or set(part["scores"]) != set(names):
            raise ValueError("mismatched plan")
        ids = {r["id"] for r in [r for r in rows if r["panel"] != "practice"][shard::3]}
        for label, logits in part["scores"].items():
            if set(logits) != ids or set(records[label]) & ids:
                raise ValueError("missing or overlapping shards")
            for k, v in logits.items():
                if len(v) != 4 or not all(math.isfinite(a) for a in v):
                    raise ValueError("invalid logits")
                records[label][k] = int(np.argmax(v))
        times.append({k: part[k] for k in ("seconds", "peak")})
    return records, times


def totals(rows, pred):
    if not rows or not pred:
        raise ValueError("empty sample")
    return {
        g: sum(pred[r["id"]] == r["gold"] for r in rows if r["group"] == g)
        for g in plan.DOMAINS
    }


def choose(rows, records):
    dev = [r for r in rows if r["panel"] == "dev"]
    ref = totals(dev, records["packed"])
    policy = {
        g: g if totals(dev, records[g])[g] >= ref[g] - 1 else "packed"
        for g in plan.DOMAINS
    }
    return policy


def policy_predictions(records, config, policy):
    outputs = {}
    for name, a, b in (
        ("gated", "route", "packed"),
        ("gated_table", "route_table", "mixed_table"),
        ("gated_random", "matched", "packed"),
    ):
        outputs[name] = {
            k: records[a if policy.get(g, "packed") != "packed" else b][k]
            for k, g in config["routes"].items()
        }
    return outputs


def compare(rows, a, b, reps=4000):
    """Paired sampling within domains. Keep two directions of a capital fact together."""
    rng = np.random.default_rng(110041)
    samples = np.zeros(reps)
    gains = losses = 0
    for group in plan.DOMAINS:
        pairs = {}
        for r in rows:
            if r["group"] != group:
                continue
            i = r["id"]
            key = int(i.rsplit("-", 1)[1]) // 2 if group == "capital" else i
            val = int(b[i] == r["gold"]) - int(a[i] == r["gold"])
            gains += val > 0
            losses += val < 0
            pairs[key] = pairs.get(key, 0) + val
        diff = np.array(list(pairs.values()))
        if len(diff):
            samples += rng.choice(diff, (reps, len(diff))).sum(-1)
    q = np.percentile(100 * samples / len(rows), [2.5, 5, 97.5])
    return {
        "gained": gains,
        "lost": losses,
        "difference_pp": round(100 * (gains - losses) / len(rows), 3),
        "interval95_pp": [round(float(q[0]), 3), round(float(q[2]), 3)],
        "lower_one_sided95_pp": round(float(q[1]), 3),
        "within_two_pp": bool(q[1] > -2),
    }


def report(rows, records):
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or any(set(p) != ids for p in records.values()):
        raise ValueError("wrong panel")
    return {
        k: (d := totals(rows, v)) | {"total": sum(d.values())}
        for k, v in records.items()
    }


def preliminary(root):
    records, times = load(root, "fixed")
    rows = [r for r in plan.check(root) if r["panel"] == "test"]
    print("fixed", times)
    for k, v in records.items():
        d = totals(rows, v)
        print(k, sum(d.values()), *d.values())


def freeze_policy(root):
    data = plan.check(root)
    fixed, t1 = load(root, "fixed")
    nxt, t2 = load(root, "next")
    conf = preflight.read(root / "adaptive.json")
    records = fixed | nxt
    policy = choose(data, records)
    route = {
        "plan": plan.digest(conf),
        "fallback": policy,
        "dev": {
            k: totals([r for r in data if r["panel"] == "dev"], v)
            for k, v in records.items()
        },
        "timings": [t1, t2],
    }
    dest = root / "policy.json"
    if dest.exists() and preflight.read(dest) != route:
        raise ValueError("changed routing")
    full.dump(dest, route)
    records.update(policy_predictions(records, conf, policy))
    rows = [r for r in data if r["panel"] == "test"]
    subset = {k: {r["id"]: v[r["id"]] for r in rows} for k, v in records.items()}
    scores = report(rows, subset)
    comparisons = {}
    for a, b in [
        ("original", "packed"),
        ("packed", "core"),
        ("rand_core", "core"),
        ("packed", "no_core"),
        ("packed", "gated"),
        ("matched", "route"),
        ("gated_random", "gated"),
        ("packed", "mixed"),
        ("packed", "mixed_table"),
        ("packed", "int8_table"),
        ("mixed_table", "gated_table"),
        ("packed", "gated_table"),
        ("recipient", "transplant"),
        ("placebo", "transplant"),
    ]:
        comparisons[f"{b}-vs-{a}"] = compare(rows, subset[a], subset[b])
    for g in plan.DOMAINS:
        domain = [r for r in rows if r["group"] == g]
        for a, b in [("core", g), ("matched", g), ("packed", g)]:
            comparisons[f"{g}-only-vs-{a}"] = compare(domain, subset[a], subset[b])
    for a in ("recipient", "placebo"):
        comparisons["math-transfer-vs-" + a] = compare(
            [r for r in rows if r["group"] == "math"], subset[a], subset["transplant"]
        )
    summary = {
        "revision": preflight.REVISION,
        "rules": plan.RULES,
        "policy": policy,
        "adaptive": plan.digest(conf),
        "routed_as_expected": sum(conf["routes"][r["id"]] == r["group"] for r in rows),
        "scores": scores,
        "comparisons": comparisons,
        "timings": [t1, t2],
    }
    full.dump(root / "review.json", summary)
    full.dump(root / "predictions.json", subset)
    print("POLICY", policy)
    for k, d in scores.items():
        print(k, d["total"], *[d[g] for g in plan.DOMAINS])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fixed", action="store_true")
    a = p.parse_args()
    (preliminary if a.fixed else freeze_policy)(a.root)
