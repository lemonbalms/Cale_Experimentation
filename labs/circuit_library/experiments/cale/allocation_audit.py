"""Replay controls and report matched question contrasts, without loading Qwen4."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cale import allocation, geometry, paired_audit, preflight


def contrasts(cases, groups):
    """Use the same draw and questions on both sides of every comparison."""
    results = {}
    for cut in allocation.CUTS:
        for seed in allocation.SEEDS:
            chain = [(group, f"{cut}-{group}-{seed}") for group in allocation.GROUPS]
            chain.append(("activation", f"{cut}-activation"))
            for (start, a), (end, b) in itertools.pairwise(chain):
                if not (a in cases and b in cases):
                    continue
                left, right = cases[a], cases[b]
                fields = ["both"]
                if "content" in next(iter(left.values())) and "content" in next(
                    iter(right.values())
                ):
                    fields.extend(["content", "strict"])
                key = f"{cut}/{seed}/{end}-{start}"
                results[key] = {
                    split: {
                        metric: paired_audit.contrast(right, left, ids, metric)
                        for metric in fields
                    }
                    for split, ids in groups.items()
                }
    return results


def normalized_scores(scores):
    """Layer-balanced diagnostic only. Never feeds the frozen mask selection."""
    weights = scores.astype(np.float64)
    totals = weights.sum(axis=(1, 2), keepdims=True)
    if not np.isfinite(weights).all() or (weights < 0).any() or (totals <= 0).any():
        raise ValueError("invalid calibration")
    return weights / weights.sum(), weights / totals / len(weights)


def concentration(root, stats):
    folder = root / "results" / allocation.STUDY
    prior = root / "results/full-1000"
    raw, balanced = normalized_scores(np.load(prior / "t5.npy", allow_pickle=False))
    shares = raw.sum(axis=2)
    layer, expert = map(int, np.unravel_index(shares.argmax(), shares.shape))
    calibration = {
        "top_layer_expert": [layer, expert],
        "expert_share": float(shares[layer, expert]),
        "layer_share": float(shares[layer].sum()),
        "largest_channel_share": float(raw.max()),
        "earlier_share": {},
    }
    for n in (1, 3):
        early, _ = normalized_scores(np.load(prior / f"t{n}.npy", allow_pickle=False))
        calibration["earlier_share"][n] = float(early[layer, expert].sum())
    for name, info in stats.items():
        keep = np.load(folder / "masks" / (name + ".npy"), allow_pickle=False)
        info.update(
            full_experts=int(keep.all(axis=2).sum()),
            full_score_fraction=float(shares[keep.all(axis=2)].sum()),
            balanced_fraction=float(balanced[keep].sum()),
            top_expert_channels=int(keep[layer, expert].sum()),
        )
    return calibration


def summarize(root, partial=False):
    folder = root / "results" / allocation.STUDY
    plan = allocation.check(root)
    progress = preflight.read(folder / "progress.json")
    if not 1 <= progress["finished"] <= len(plan["jobs"]):
        raise ValueError("bad progress")
    plan_sha = geometry.digest(folder / "plan.json")
    data = {"counts": progress, "plan": plan_sha}
    if not partial:
        runtime = preflight.read(folder / "complete.json")
        if (
            runtime["plan"] != plan_sha
            or progress != allocation.TOTALS
            or any(runtime[k] != v for k, v in progress.items())
        ):
            raise ValueError("inconsistent run totals")
        stats = preflight.read(folder / "masks.json")
        if allocation.build(root, verify=True) != stats:
            raise ValueError("different regenerated controls")
        data["calibration"] = concentration(root, stats)
        data.update(runtime=runtime, mask_summary=stats)
    groups = {
        g: [q["id"] for q in plan["tasks"] if q["split"] == g]
        for g in ("math", "capital")
    }
    cases = {}
    by_item = {}
    hashes = {}
    count = Counter()
    for method, cut, generate in plan["jobs"][: progress["finished"]]:
        key = f"{cut}-{method}"
        path = folder / key
        files = {"choice.json"}
        if generate:
            files.update({"free-0.json", "free-1.json"})
        if files != {f.name for f in path.glob("*.json")}:
            raise ValueError(f"{key}: extra or missing output")
        rows = paired_audit.score(path, plan["tasks"], generate)
        for file in sorted(files):
            hashes[f"{key}/{file}"] = geometry.digest(path / file)
        if key in cases:
            raise ValueError("repeated case")
        count.update(finished=1, free=int(generate) * len(rows), choice=2 * len(rows))
        cases[key] = {}
        for group, ids in groups.items():
            acc = Counter()
            for i in ids:
                acc.update(rows[i])
            if generate and acc["content"] + acc["limit"] + acc["empty"] > len(ids):
                raise ValueError("invalid totals")
            cases[key][group] = dict(acc)
        by_item[key] = rows
    if dict(count) != progress:
        raise ValueError("wrong output counts")
    data.update(cases=cases, contrasts=contrasts(by_item, groups), outputs=hashes)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--brief", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = summarize(Path.cwd(), args.partial)
    if args.brief:
        paired_audit.brief(result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
