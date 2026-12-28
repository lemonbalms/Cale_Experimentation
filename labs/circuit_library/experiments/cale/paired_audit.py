"""Validate all held-out IDs and produce per-task paired results without GPU use."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cale import geometry, heldout, paired, preflight


def score(folder, tasks, generate):
    fixed = preflight.read(folder / "choice.json")
    answers = {}
    if generate:
        for k in (0, 1):
            for a in preflight.read(folder / f"free-{k}.json"):
                if a["id"] in answers:
                    raise ValueError("repeated free response")
                answers[a["id"]] = a
        if set(answers) != {row["id"] for row in tasks}:
            raise ValueError("missing or extra free IDs")
    lookup = {(a["id"], a["rotation"]): a["logits"] for a in fixed}
    if len(fixed) != len(lookup) or set(lookup) != {
        (r["id"], s) for r in tasks for s in (0, 1)
    }:
        raise ValueError("duplicate, missing or extra choice IDs")
    results = {}
    for row in tasks:
        key = row["id"]
        choices = []
        for rot in (0, 1):
            s = np.asarray(lookup[key, rot])
            if s.shape != (4,) or not np.isfinite(s).all():
                raise ValueError("invalid label logits")
            best = np.flatnonzero(s == s.max())
            choices.append(
                row["options"][(int(best[0]) + rot) % 4] if len(best) == 1 else None
            )
        stat = {
            "correct_orders": sum(x == row["gold"] for x in choices),
            "both": all(x == row["gold"] for x in choices),
            "ties": choices.count(None),
            "stable": choices[0] is not None and choices[0] == choices[1],
        }
        if generate:
            a = answers[key]
            if (
                a["status"] not in ("ok", "limit", "empty")
                or not 0 <= a["tokens"] <= 512
                or (a["status"] == "limit") != (a["tokens"] == 512)
                or (a["status"] == "ok") != bool(a["answer"].strip())
            ):
                raise ValueError("invalid free record")
            strict, content = heldout.grade(a, row)
            stat.update(
                strict=strict,
                content=content,
                limit=a["status"] == "limit",
                limit_but_both=a["status"] == "limit" and stat["both"],
                empty=a["status"] == "empty",
                generated_tokens=a["tokens"],
            )
        results[key] = stat
    return results


def contrast(a, b, keys, metric):
    wins = [k for k in keys if a[k][metric] and not b[k][metric]]
    losses = [k for k in keys if b[k][metric] and not a[k][metric]]
    return {"gains": wins, "losses": losses}


def overlap_info(out, cut):
    active = np.load(geometry.mask_path(out, cut, "activation"), allow_pickle=False)
    counts = active.sum(axis=-1)
    size = active.shape[-1]
    total = int(active.sum())
    return {
        "full_experts": int(np.sum(counts == size)),
        "full_share": float(np.sum(counts == size) * size / total),
        "expected_random_overlap": float(np.square(counts).sum() / (size * total)),
    }


def summarize(root, partial=False):
    out = root / "results" / geometry.STUDY
    manifest = paired.check(root)
    groups = {
        g: [r["id"] for r in manifest["tasks"] if r["split"] == g]
        for g in ("math", "capital")
    }
    progress = preflight.read(out / "progress.json")
    if not partial:
        complete = preflight.read(out / "complete.json")
        if (
            complete["plan"] != geometry.digest(out / "plan.json")
            or any(complete[k] != progress[k] for k in ("finished", "choice", "free"))
            or progress != {"finished": 31, "free": 840, "choice": 2480}
        ):
            raise ValueError("incorrect run totals")
        if geometry.build(root, out, verify=True) != preflight.read(out / "masks.json"):
            raise ValueError("mask replay failed")
    jobs = manifest["jobs"][: progress["finished"]]
    cases = {}
    paired_diffs = {}
    hashes = {}
    ids = set()
    for method, cut, generate in jobs:
        key = f"{cut}-{method}"
        folder = out / key
        rows = score(folder, manifest["tasks"], generate)
        for file in sorted(folder.glob("*.json")):
            hashes[str(file.relative_to(out))] = geometry.digest(file)
        cases[key] = {}
        for g, questions in groups.items():
            sums = Counter()
            for i in questions:
                sums.update(rows[i])
                ids.add((key, i))
            cases[key][g] = dict(sums)
        if method == "activation":
            active = rows
        elif method == "geometry":
            paired_diffs[cut] = {
                g: {
                    metric: contrast(rows, active, qs, metric)
                    for metric in ("content", "strict", "both")
                }
                for g, qs in groups.items()
            }
    if (
        len(ids) * 2 != progress["choice"]
        or sum(int(j[2]) * 40 for j in jobs) != progress["free"]
    ):
        raise ValueError("total count mismatch")
    result = {
        "counts": progress,
        "cases": cases,
        "geometry_vs_activation": paired_diffs,
        "outputs": hashes,
        "plan": geometry.digest(out / "plan.json"),
    }
    if not partial:
        result["runtime"] = complete
        result["mask_summary"] = preflight.read(out / "masks.json")["masks"]
        result["overlap"] = {cut: overlap_info(out, cut) for cut in geometry.CUTS}
    return result


def brief(data):
    for key, case in data["cases"].items():
        print(
            key,
            *[
                " ".join(
                    str(row.get(k, "-"))
                    for k in (
                        "strict",
                        "content",
                        "limit",
                        "empty",
                        "correct_orders",
                        "both",
                        "ties",
                    )
                )
                for row in case.values()
            ],
            sep=" | ",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    result = summarize(Path.cwd(), args.partial)
    if args.brief:
        brief(result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
