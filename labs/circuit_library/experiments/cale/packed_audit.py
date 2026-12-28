"""Reconcile packed output files against an earlier masked run, on CPU."""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.cale import cross_domain, pack_model, paired_audit, preflight


def pairs(folder, tasks):
    scores = paired_audit.score(folder, tasks, True)
    responses = [r for i in (0, 1) for r in preflight.read(folder / f"free-{i}.json")]
    choices = preflight.read(folder / "choice.json")
    answers = {r["id"]: r for r in responses}
    lookup = {(r["id"], r["rotation"]): r["logits"] for r in choices}
    return scores, answers, lookup


def compare(reference, actual, tasks):
    before, ref_text, ref_choices = pairs(reference, tasks)
    after, text, choices = pairs(actual, tasks)
    changes = {}
    for k in ("content", "strict", "limit", "both"):
        changes[k] = paired_audit.contrast(after, before, text.keys(), k)
    totals = {}
    for g in ("math", "capital"):
        c = Counter()
        for q in tasks:
            if q["split"] == g:
                c.update(after[q["id"]])
        totals[g] = dict(c)
    return {
        "identical_free_records": sum(text[k] == ref_text[k] for k in text),
        "identical_choice_vectors": sum(choices[k] == ref_choices[k] for k in choices),
        "same_final_text": sum(
            text[k]["answer"] == ref_text[k]["answer"] for k in text
        ),
        "changes": changes,
        "cases": totals,
    }


def study(folder, reference):
    meta = preflight.read(folder / "55-blend" / "packed.json")
    if meta["mask"] != "55-blend" or meta["revision"] != preflight.REVISION:
        raise ValueError("wrong model or mask")
    tasks = [r for r in cross_domain.questions() if r["series"] == "test"]
    if preflight.read(reference / "plan.json")["tasks"] != tasks:
        raise ValueError("test prompts changed")
    base = reference / meta["mask"]
    audit = preflight.read(reference / "audit.json")
    if audit["masks"][meta["mask"]]["sha256"] != meta["sha256"]:
        raise ValueError("different reference mask")
    for f in ("choice.json", "free-0.json", "free-1.json"):
        if pack_model.digest(base / f) != audit["outputs"][meta["mask"] + "/" + f]:
            raise ValueError("reference output changed")
    data = {k: v for k, v in meta.items() if k not in ("files", "common", "experts")}
    data["reference_plan"] = audit["plan"]
    data["kernel"] = preflight.read(folder / "bench.json")
    data["reference"] = audit["cases"][meta["mask"]]
    data["artifact_bytes"] = sum(
        f.stat().st_size for f in (folder / meta["mask"]).rglob("*") if f.is_file()
    )
    for method in ("exact", "direct"):
        current = folder / method
        report = preflight.read(current / "complete.json")
        if method != report["mode"]:
            raise ValueError("run mode mismatch")
        comp = compare(base, current, tasks)
        if comp["cases"] != report["cases"]:
            raise ValueError("score total mismatch")
        comp["memory_gib"] = report["memory_gib"]
        comp["batches_s"] = report["batches_s"]
        comp["outputs"] = {
            f.name: pack_model.digest(f) for f in sorted(current.glob("*.json"))
        }
        data[method] = comp
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.folder, args.reference), indent=2))
