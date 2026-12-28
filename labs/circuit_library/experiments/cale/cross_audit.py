"""CPU audit of the fourth study, with both directions paired by test question."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cale import cross_domain as cross
from experiments.cale import cross_masks as masks
from experiments.cale import geometry, paired_audit, preflight


def paired_difference(own, other, ids, metric):
    diff = paired_audit.contrast(own, other, ids, metric)
    up, down = len(diff["gains"]), len(diff["losses"])
    n = up + down
    tail = sum(math.comb(n, i) for i in range(min(up, down) + 1))
    return {**diff, "net": up - down, "two_sided_p": min(1.0, 2 * tail / 2**n)}


def transfers(cases, groups):
    contrasts = {}
    for cut in masks.CUTS:
        for method in masks.METHODS:
            key = f"{cut}-{method}"
            x, y = [key + "-" + g for g in masks.DOMAINS]
            if x not in cases or y not in cases:
                continue
            metrics = ["both"]
            if "content" in next(iter(cases[x].values())) and "content" in next(
                iter(cases[y].values())
            ):
                metrics += ["content", "strict", "limit"]
            contrasts[key] = {}
            for group, own, other in (("math", x, y), ("capital", y, x)):
                contrasts[key][group] = {
                    metric: paired_difference(
                        cases[own], cases[other], groups[group], metric
                    )
                    for metric in metrics
                }
    return contrasts


def overlap(x, y):
    if x.shape != y.shape or not x.any() or x.sum() != y.sum():
        raise ValueError("unmatched mask budgets")
    keep = int(x.sum())
    shared = int((x & y).sum())
    a = x.sum(2)
    b = y.sum(2)
    return {
        "kept": keep,
        "shared": shared,
        "share": shared / keep,
        "jaccard": shared / (2 * keep - shared),
        "shared_budget": int(np.minimum(a, b).sum()) / keep,
        "same_counts": int((a == b).sum()),
        "experts_in_both": int(((a > 0) & (b > 0)).sum()),
        "experts_in_one": int(((a > 0) ^ (b > 0)).sum()),
    }


def comparisons(out, stats):
    def mask(name):
        return masks.read_mask(out, name, stats[name])

    values = {}
    for cut in masks.CUTS:
        for method in masks.METHODS:
            name = f"{cut}-{method}"
            values[name] = overlap(mask(name + "-math"), mask(name + "-capital"))
        for domain in masks.DOMAINS:
            values[f"{cut}-repeat-{domain}"] = overlap(
                mask(f"{cut}-a-{domain}"), mask(f"{cut}-b-{domain}")
            )
        a, b = mask(f"{cut}-a-math"), mask(f"{cut}-a-capital")
        mix = mask(f"{cut}-blend")
        if (
            np.any((a & b) & ~mix)
            or np.any(mix & ~(a | b))
            or abs(int((mix & a).sum()) - int((mix & b).sum())) > 1
        ):
            raise ValueError("blend differs from equal split")
    return values


def write_items(stream, tasks, items):
    """One row per condition and question. Leave unmeasured scores blank."""
    columns = [
        "condition",
        "id",
        "subject",
        "question",
        "gold",
        "correct_orders",
        "both",
        "ties",
        "stable",
        "strict",
        "content",
        "limit",
        "limit_but_both",
        "empty",
        "generated_tokens",
    ]
    stream.write("\ufeff")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for name, answers in items.items():
        for row in tasks:
            rid = row["id"]
            writer.writerow(
                {
                    "condition": name,
                    "id": rid,
                    "subject": row["split"],
                    "question": row["prompt"].split("?")[0] + "?",
                    "gold": row["gold"],
                    **{key: int(val) for key, val in answers[rid].items()},
                }
            )


def summarize(root, partial=False, item_stream=None):
    out = root / "results" / masks.STUDY
    manifest = cross.check(root)
    progress = preflight.read(out / "progress.json")
    digest = geometry.digest(out / "plan.json")
    if not 1 <= progress["finished"] <= len(manifest["jobs"]):
        raise ValueError("bad progress")
    data = {"counts": progress, "plan": digest}
    if not partial:
        complete = preflight.read(out / "complete.json")
        if (
            complete["plan"] != digest
            or complete["library"] != geometry.digest(out / "library.json")
            or progress != masks.TOTALS
            or any(complete[k] != v for k, v in progress.items())
        ):
            raise ValueError("different plan, counts or library")
        library = preflight.read(out / "library.json")
        if (
            library["traces"] != geometry.digest(out / "traces.json")
            or library["scores"]
            != cross.average(out, manifest["observations"], verify=True)
            or library["masks"] != masks.measure(out, verify=True)
        ):
            raise ValueError("trace, scores or masks changed")
        data.update(
            runtime=complete,
            traces=preflight.read(out / "traces.json"),
            masks=library["masks"],
            overlaps=comparisons(out, library["masks"]),
        )
    groups = {
        g: [r["id"] for r in manifest["tasks"] if r["split"] == g]
        for g in masks.DOMAINS
    }
    counts = Counter()
    cases = {}
    items = {}
    files = {}
    for name, free in manifest["jobs"][: progress["finished"]]:
        folder = out / name
        expected = {"choice.json"}
        if free:
            expected.update(("free-0.json", "free-1.json"))
        if name in cases or expected != {p.name for p in folder.glob("*.json")}:
            raise ValueError("duplicate condition, missing or extra file")
        for f in sorted(expected):
            files[f"{name}/{f}"] = geometry.digest(folder / f)
        answers = paired_audit.score(folder, manifest["tasks"], free)
        items[name] = answers
        cases[name] = {}
        for group, ids in groups.items():
            sums = Counter()
            for rid in ids:
                sums.update(answers[rid])
            cases[name][group] = dict(sums)
        counts.update(
            finished=1, free=len(answers) * int(free), choice=2 * len(answers)
        )
    if dict(counts) != progress:
        raise ValueError("inconsistent counts")
    data.update(cases=cases, outputs=files, contrasts=transfers(items, groups))
    if item_stream is not None:
        write_items(item_stream, manifest["tasks"], items)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--brief", action="store_true")
    mode.add_argument("--items-csv", action="store_true")
    args = parser.parse_args()
    data = summarize(Path.cwd(), args.partial, sys.stdout if args.items_csv else None)
    if args.brief:
        paired_audit.brief(data)
    elif not args.items_csv:
        print(json.dumps(data, ensure_ascii=False, indent=2))
