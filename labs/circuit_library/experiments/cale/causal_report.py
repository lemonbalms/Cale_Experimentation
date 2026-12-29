"""Re-score on the researcher host. Export only numerical evidence and verify it offline."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.cale import causal_ifeval as ci
from experiments.cale import causal_masks as masks
from experiments.cale import causal_plan as plan
from experiments.cale import causal_transfer as transfer
from experiments.cale import full, lab_plan, preflight
from experiments.cale import ifeval_original as original
from experiments.cale.causal_stats import check, correct, summarize_ifeval, trials

EVIDENCE = "causal-evidence.json"
REPORT = "causal-report.json"
ARCHIVE = "causal-masks.npz"


def rescore(root, name):
    folder = root / "ifeval"
    records = []
    for file in sorted((folder / name).glob("batch-*.json")):
        row = preflight.read(file)
        keys = [v["key"] for v in row["answers"]]
        check(
            row["signature"] == lab_plan.digest([ci.DATA, name, keys, ci.LIMIT]),
            "batch signature",
        )
        records.extend(row["answers"])
    rows = ci.panel(folder, name)
    result = ci.evaluate(rows, records)
    result["name"] = name
    check(result == preflight.read(folder / (name + ".json")), "score mismatch")
    replies = {v["key"]: v for v in records}

    # Diagnostic only. Never substitute for the official instruction scorer.
    def repetitive(v):
        s = "".join(v.split())
        return len(s) >= 32 and Counter(s).most_common(1)[0][1] >= len(s) * 0.9

    result["capped"] = [r.key for r in rows if replies[r.key]["capped"]]
    result["dominant_char"] = [
        r.key for r in rows if repetitive(replies[r.key]["response"])
    ]
    print(
        "Verified", name, result["truncated"], len(result["dominant_char"]), flush=True
    )
    return result


def audit_masks(record, bank, group):
    for key, value in {
        "masks": {k: masks.hashmask(v) for k, v in bank.items()},
        "counts": {k: int(v.sum()) for k, v in bank.items()},
        "overlap": {k: int((v & bank[group]).sum()) for k, v in bank.items()},
    }.items():
        check(record[key] == value, "mask " + key)
    check(
        not (bank["reinsert"] & bank[group]).any()
        and np.array_equal(bank["reinsert"] | bank[group], bank["joint"]),
        "union treatment",
    )
    check(set(record["results"]) == set(bank) | {"base"}, "missing treatment")
    for k, v in bank.items():
        if k.startswith(group + "-"):
            check(np.array_equal(v.sum(-1), bank[group].sum(-1)), "expert capacity")


def collect_trial(root):
    from experiments.cale import causal_gpu

    rows = plan.rows(root, "a+b")
    data = {"policy": preflight.read(root / "policy.json"), "test": {}, "dev": {}}
    for g in plan.TARGETS:
        data["dev"][g] = preflight.read(root / f"dev-{g}.json")
        rec = preflight.read(root / f"test-{g}.json")
        check(rec["panel"] == lab_plan.digest(rows), "changed panel")
        bank = causal_gpu.trial_masks(root, g)
        audit_masks(rec, bank, g)
        data["test"][g] = rec
        print("Matched", root.name, g, flush=True)
    return data


def collect(root):
    data = {
        "plan": preflight.read(root / "plan.json"),
        "confirm": preflight.read(root / "refine/confirm.json"),
        "refinement": preflight.read(root / "refine/refinement.json"),
        "dense": preflight.read(root / "dense.json"),
        "ifeval": {name: rescore(root, name) for name in ci.DENSE + ci.COMPACT},
    }
    folder = root / "ifeval" / original.NAME
    if folder.exists():
        data["original"] = original.provenance(folder)
        data["ifeval"][original.NAME] = rescore(root, original.NAME)
    check(
        data["dense"]["plan"] == preflight.read(root / "dense-plan.json"),
        "dense plan mismatch",
    )
    with np.load(root / "dense.npz", allow_pickle=False) as z:
        for k, v in data["dense"]["plan"]["sha"].items():
            check(
                v == masks.hashmask(z[k]) and (z[k].sum(-1) == 96).all(), "dense mask"
            )
        check(
            np.array_equal(
                z["q3-random"], masks.shuffle(z["q3-target"], plan.SEEDS[0])
            ),
            "dense control",
        )
    data["transfer"] = preflight.read(root / "transfer.json")
    check(
        preflight.read(root / "transfer-plan.json") == transfer.contract(),
        "transfer plan",
    )
    check(
        data["transfer"]["masks"]
        == {k: masks.hashmask(v) for k, v in transfer.controls(root).items()},
        "transfer treatments",
    )
    data["first"] = collect_trial(root)
    data["second"] = collect_trial(root / "refine")
    return data


def verify_selection(dev, policy, refined):
    rows = [r for r in plan.build() if r["phase"] == "dev"]
    base = dev["math"]["results"]["base"]
    stats = {"base": masks.by_group(rows, base)}
    choices = {}
    for g in plan.TARGETS:
        doc = dev[g]
        check(
            doc["panel"] == lab_plan.digest(rows) and doc["results"]["base"] == base,
            "dev baseline",
        )
        names = (
            [f"{g}-ratio-{n}" for n in masks.REFINEMENT["channels_per_layer"]]
            if refined
            else masks.variants(g)
        )
        check(set(doc["results"]) == set(names) | {"base"}, "dev arms")
        for k in names:
            correct(rows, doc["results"][k])
            stats[k] = masks.by_group(rows, doc["results"][k])
        choices[g] = max(
            names, key=lambda k, g=g: masks.utility(stats["base"], stats[k], g)
        )
    check(
        choices == policy["chosen"] and set(stats) == set(policy["dev"]),
        "changed dev winner",
    )
    for k, v in stats.items():
        for g in plan.GROUPS:
            for key in ("prob", "acc"):
                check(
                    abs(v[g][key] - policy["dev"][k][g][key]) < 1e-10, "dev statistics"
                )
    return choices


def analyze_trial(data, refined=False):
    rows = [r for r in plan.build(confirm=refined) if r["phase"] in ("a", "b")]
    policy = data["policy"]
    doc = {"chosen": verify_selection(data["dev"], policy, refined), "groups": {}}
    for group, rec in data["test"].items():
        check(
            rec["panel"] == lab_plan.digest(rows)
            and rec["selection"] == lab_plan.digest(policy),
            "heldout identity",
        )
        ref = data["test"]["math"]["results"]
        scores = rec["results"]
        for key in ("base", "joint"):
            check(scores[key] == ref[key], "inconsistent " + key)
        check(ref["restore"] == ref["base"], "restoration")
        check(set(scores) == set(rec["masks"]) | {"base"}, "conditions")
        count = 40 * int(policy["chosen"][group].split("-")[-1])
        check(rec["counts"][group] == count, "changed budget")
        result = trials(
            rows, {k: v for k, v in scores.items() if not k.startswith("prior-")}, group
        )
        if refined:
            prior = {
                k.removeprefix("prior-"): v
                for k, v in scores.items()
                if k.startswith("prior-") or k == "base"
            }
            result["retested_original"] = trials(rows, prior, group)
        result["overlap"] = rec["overlap"]
        result["channels"] = count
        doc["groups"][group] = result
    check(set(doc["groups"]) == set(plan.TARGETS), "missing domain")
    return doc


def summarize(data):
    check(
        data["plan"] == plan.contract() and data["confirm"] == plan.confirmation(),
        "changed plan",
    )
    check(data["refinement"] == masks.REFINEMENT, "changed followup")
    check(
        data["transfer"]["masks"]["code"]
        == data["second"]["test"]["code"]["masks"]["code"],
        "changed index mask",
    )
    rows = [r for r in plan.build() if r["phase"] in ("a", "b")]
    dense = data["dense"]
    check(
        dense["panel"] == lab_plan.digest(rows)
        and dense["results"]["q3"] == dense["results"]["restore"],
        "dense restoration",
    )
    measurements = {}
    for k, v in dense["results"].items():
        z = correct(rows, v)
        measurements[k] = {
            g: int(z[[r["group"] == g for r in rows]].sum()) for g in plan.GROUPS
        }
    required = set(ci.DENSE + ci.COMPACT)
    if "original" in data:
        required.add(original.NAME)
        original.verify_provenance(data["original"], data["ifeval"].get(original.NAME))
    check(set(data["ifeval"]) == required, "missing IFEval run")
    follow = summarize_ifeval(data["ifeval"])
    for name, run in data["ifeval"].items():
        capped = set(run["capped"])
        repetitive = set(run["dominant_char"])
        check(
            len(capped) == run["truncated"]
            and (capped | repetitive) <= set(run["keys"]),
            "invalid flags",
        )
        passed = {
            k
            for k, h in zip(run["keys"], run["strict"]["hits"], strict=True)
            if "0" not in h
        }
        follow[name].update(
            dominant_char=len(repetitive),
            capped_pass=len(passed & capped),
            dominant_pass=len(passed & repetitive),
        )
    for g in plan.TARGETS:
        first = data["first"]["test"][g]["masks"]
        second = data["second"]["test"][g]["masks"]
        for k, v in first.items():
            if k == g or k.startswith(g + "-"):
                check(second["prior-" + k] == v, "prior mask changed")
    return {
        "digest": lab_plan.digest(data),
        "transfer": transfer.score(data["transfer"]),
        "first": analyze_trial(data["first"]),
        "second": analyze_trial(data["second"], True),
        "dense_correct": measurements,
        "ifeval": follow,
    }


def export_masks(root, folder, data):
    keep = {}
    for key, source in [("first", root), ("second", root / "refine")]:
        with np.load(source / "candidates.npz", allow_pickle=False) as bank:
            for name in data[key]["policy"]["chosen"].values():
                keep[name] = bank[name]
    with np.load(root / "dense.npz", allow_pickle=False) as bank:
        keep.update({name: np.packbits(bank[name], axis=-1) for name in bank.files})
    np.savez_compressed(folder / ARCHIVE, **keep)
    verify_masks(folder, data)


def verify_masks(folder, data):
    with np.load(folder / ARCHIVE, allow_pickle=False) as bank:
        names = set()
        for key in ("first", "second"):
            trial = data[key]
            union = np.zeros((40, 256, 512), bool)
            for group, name in trial["policy"]["chosen"].items():
                packed = bank[name]
                names.add(name)
                check(
                    packed.shape == (40, 256, 64) and packed.dtype == np.uint8,
                    "packed shape",
                )
                check(
                    masks.hashmask(packed) == trial["policy"]["candidates"][name],
                    "selected channel file",
                )
                mask = np.unpackbits(packed, axis=-1).view(bool)
                check(
                    (mask.sum((1, 2)) == int(name.split("-")[-1])).all(),
                    "channel budget",
                )
                hashes = trial["test"][group]["masks"]
                check(masks.hashmask(mask) == hashes[group], "unexpected mask")
                for j, seed in enumerate(plan.SEEDS):
                    check(
                        masks.hashmask(masks.shuffle(mask, seed))
                        == hashes[group + f"-random{j}"],
                        "seed replay",
                    )
                union |= mask
            for doc in trial["test"].values():
                check(doc["masks"]["joint"] == masks.hashmask(union), "union mask")
        for name, digest in data["dense"]["plan"]["sha"].items():
            names.add(name)
            mask = np.unpackbits(bank[name], axis=-1).view(bool)
            check(
                mask.shape == (28, 6144) and masks.hashmask(mask) == digest,
                "dense file",
            )
        check(set(bank.files) == names, "archive entries")


def generate(root):
    data = collect(root)
    results = summarize(data)
    folder = root / "export"
    folder.mkdir(exist_ok=True)
    export_masks(root, folder, data)
    full.atomic(
        folder / EVIDENCE,
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n",
    )
    full.dump(folder / REPORT, results)
    print("PASS", results["digest"])


def verify(folder):
    data = preflight.read(folder / EVIDENCE)
    verify_masks(folder, data)
    result = summarize(data)
    check(preflight.read(folder / REPORT) == result, "statistics changed")
    print("PASS", result["digest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["generate", "verify"])
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    (generate if a.operation == "generate" else verify)(a.folder)
