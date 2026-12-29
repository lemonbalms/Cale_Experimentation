"""Per-layer selection and capacity-controlled random ablations."""

import argparse
from pathlib import Path

import numpy as np

from experiments.cale import causal_plan as p
from experiments.cale import full, lab_plan, preflight


def specificity(features, norm, domain, method):
    energy = np.stack([np.sqrt(features[k][0]) * norm for k in p.GROUPS])
    signed = np.stack([features[k][1] for k in p.GROUPS])
    absolute = np.stack([features[k][2] for k in p.GROUPS])
    i = p.GROUPS.index(domain)

    def normalized(scores):
        return scores / (
            np.mean(np.abs(scores), axis=tuple(range(1, scores.ndim)), keepdims=True)
            + 1e-15
        )

    if method in ("activation", "ratio"):
        positive = other = normalized(energy)
    elif method == "gradient":
        # Favor a consistent positive effect. Penalize important channels in controls, irrespective of sign.
        den = (
            absolute.reshape(len(absolute), -1)
            .mean(1)
            .reshape((-1,) + (1,) * norm.ndim)
            + 1e-15
        )
        positive = signed / den
        other = absolute / den
    else:
        raise ValueError("unknown ranking")
    control = np.delete(other, i, axis=0).max(axis=0)
    result = positive[i] / (
        (1 + control / 8) ** 2 if method == "ratio" else np.sqrt(1 + control)
    )
    if not np.isfinite(result).all():
        raise ValueError("invalid channel estimate")
    return result


def best(score, count):
    if not 0 < count < score.size or not np.isfinite(score).all():
        raise ValueError("invalid count")
    m = np.zeros_like(score, dtype=bool)
    m.ravel()[np.argsort(-score.ravel(), kind="stable")[:count]] = True
    return m


def shuffle(m, seed, activity=None):
    # Rearrange only within an expert. Optional second match within 16 activity ranks.
    if m.ndim < 2 or m.dtype != bool:
        raise ValueError("invalid mask")
    width = m.shape[-1]
    rng = np.random.default_rng(seed)
    if activity is None:
        return rng.permuted(m, axis=-1)
    if m.shape != activity.shape or width % 16:
        raise ValueError("activity bins")
    rank = np.argsort(activity, axis=-1, kind="stable")
    aligned = np.take_along_axis(m, rank, axis=-1)
    randomized = rng.permuted(aligned.reshape(-1, width // 16), axis=-1).reshape(
        m.shape
    )
    result = np.empty_like(m)
    np.put_along_axis(result, rank, randomized, axis=-1)
    return result


REFINEMENT = {
    "methods": ["ratio"],
    "channels_per_layer": [16, 64, 256, 1024],
    "rule": "Routed RMS times output norm, divided by (1 + maximum control / 8)^2. Normalize each domain by layer mean.",
    "selection": "Same dev utility as round 1. Repeated panels are exploratory.",
}


def variants(g, root=None):
    if root is not None and (root / "refinement.json").exists():
        if preflight.read(root / "refinement.json") != REFINEMENT:
            raise ValueError("unknown followup")
        return [f"{g}-ratio-{n}" for n in REFINEMENT["channels_per_layer"]]
    return [f"{g}-{method}-{n}" for method in p.METHODS for n in p.BUDGETS]


def allocate(root, *, refine=False):
    parent = root
    p.rows(parent, "train")
    if refine:
        root = parent / "refine"
        p.freeze(root)
        if (root / "policy.json").exists():
            raise ValueError("selection closed")
        full.dump(root / "refinement.json", REFINEMENT)
    elif (root / "refinement.json").exists() or (root / "policy.json").exists():
        raise ValueError("selection closed")
    if not (parent / "trace.json").exists():
        raise ValueError("missing trace")
    masks = {k: [] for g in p.TARGETS for k in variants(g, root)}
    background = []
    for i in range(40):
        with np.load(
            parent / "trace" / f"layer-{i:02}.npz", allow_pickle=False
        ) as view:
            vals = {g: view[g] for g in p.GROUPS}
            norm = view["norm"]
        background.append(np.mean([x[0] for x in vals.values()], axis=0) ** 0.5 * norm)
        for g in p.TARGETS:
            for method in REFINEMENT["methods"] if refine else p.METHODS:
                priority = specificity(vals, norm, g, method)
                for count in REFINEMENT["channels_per_layer"] if refine else p.BUDGETS:
                    masks[f"{g}-{method}-{count}"].append(best(priority, count))
    data = {k: np.packbits(np.stack(v), axis=-1) for k, v in masks.items()}
    np.savez(root / "candidates.npz", **data)
    np.save(root / "background.npy", np.stack(background))
    full.dump(root / "candidates.json", {k: hashmask(v) for k, v in data.items()})
    print("MASKS", len(data), flush=True)


def hashmask(v):
    import hashlib

    return hashlib.sha256(v.tobytes()).hexdigest()


def load(root):
    meta = preflight.read(root / "candidates.json")
    with np.load(root / "candidates.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in meta}
    if any(hashmask(v) != meta[k] for k, v in data.items()):
        raise ValueError("altered candidates")
    return {k: np.unpackbits(v, axis=-1).view(bool) for k, v in data.items()}


def by_group(rows, records):
    results = {}
    for g in p.GROUPS:
        part = [r for r in rows if r["group"] == g]
        logits = np.array([records[r["id"]] for r in part], np.float64)
        gold = np.array([r["gold"] for r in part])
        correct = logits[np.arange(len(gold)), gold]
        values = np.exp(correct - np.logaddexp.reduce(logits, axis=-1))
        results[g] = {
            "acc": float((logits.argmax(1) == gold).mean()),
            "prob": float(values.mean()),
        }
    return results


def utility(reference, result, domain):
    delta = {
        k: {g: reference[g][k] - result[g][k] for g in p.GROUPS}
        for k in ("acc", "prob")
    }
    collateral = max(0, max(delta["acc"][g] for g in p.GROUPS if g != domain))
    return (
        delta["acc"][domain] - collateral - max(0, collateral - 0.05),
        delta["prob"][domain] - max(delta["prob"][g] for g in p.GROUPS if g != domain),
    )


def select(root):
    rows = p.rows(root, "dev")
    stats = {}
    ref = None
    for g in p.TARGETS:
        d = preflight.read(root / f"dev-{g}.json")
        if d["panel"] != lab_plan.digest(rows) or set(d["results"]) != set(
            variants(g, root) + ["base"]
        ):
            raise ValueError("changed dev")
        if ref is not None and ref != d["results"]["base"]:
            raise ValueError("different reference")
        ref = d["results"]["base"]
        stats.update({k: by_group(rows, v) for k, v in d["results"].items()})
    chosen = {
        g: max(variants(g, root), key=lambda k: utility(stats["base"], stats[k], g))
        for g in p.TARGETS
    }
    policy = {
        "chosen": chosen,
        "dev": stats,
        "candidates": preflight.read(root / "candidates.json"),
    }
    file = root / "policy.json"
    if file.exists() and preflight.read(file) != policy:
        raise ValueError("cannot replace selection")
    full.dump(file, policy)
    print("SELECT", chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("allocate", "select", "refine"))
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    if a.op == "select":
        select(a.root)
    else:
        allocate(a.root, refine=a.op == "refine")
