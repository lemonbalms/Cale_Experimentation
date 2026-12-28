"""Reconstruct the WSP study from immutable selection, paired outputs and the budget log."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cale import full, preflight
from experiments.cale import wsp_plan as plan
from experiments.cale import wsp_report as report


def pull(root, phase, label, rows, recipe, assets):
    meta = preflight.read(root / "plan.json")
    rec = preflight.read(root / phase / (label + ".json"))
    info = {k: assets[v] for k, v in recipe.items() if k != "mode"}
    version = plan.digest(info) if info else "base"
    key = plan.digest([meta["snapshot"], phase, label, rows, recipe["mode"], version])
    if (
        key != rec["key"]
        or version != rec["version"]
        or rec["mode"] != recipe["mode"]
        or not np.isfinite(rec["seconds"])
        or rec["seconds"] <= 0
    ):
        raise ValueError("stale generation " + label)
    return rec["records"], rec["seconds"]


def sensitivity(records, items):
    """Post-hoc diagnostics only. Never change the frozen score or selection."""
    original = plan.score(records, items)
    alternative = plan.score(
        records,
        [
            r | {"gold": "Luxembourg City"}
            if r["split"] == "capital" and r["gold"] == "Luxembourg"
            else r
            for r in items
        ],
    )
    return {
        "content_with_city_alias": sum(
            a["content"] or b["content"]
            for a, b in zip(original, alternative, strict=True)
        ),
        "strict_without_bold": plan.totals(plan.score(records, items, True))["strict"],
    }


def historical(folder, rows):
    items = preflight.read(folder / "free-0.json") + preflight.read(
        folder / "free-1.json"
    )
    idx = {r["id"]: r for r in items}
    if len(items) != len(rows) or len(idx) != len(rows):
        raise ValueError("bad reference")
    return [idx[q["id"]] for q in rows]


def audit(root, packed, baseline):
    from experiments.cale import wsp_edit as edit
    from experiments.cale import wsp_guard as guard
    from experiments.cale import wsp_harness
    from experiments.cale import wsp_search as search

    meta = preflight.read(root / "plan.json")
    snapshot = preflight.read(packed / "55-blend" / "packed.json")
    sel = search.selected(root)
    if plan.digest(snapshot) != meta["snapshot"] or snapshot["sha256"] != sel["parent"]:
        raise ValueError("checkpoint mismatch")
    practice, dev, test = [
        plan.panel(root, name) for name in ("practice", "dev", "guard")
    ]
    if (
        len({r["prompt"].split("?")[0] for rows in (practice, dev, test) for r in rows})
        != 45
    ):
        raise ValueError("prompt reuse")
    done = preflight.read(root / "complete.json")
    if preflight.read(root / "opened.json") != {
        "selection": plan.digest(sel),
        "labels": guard.labels(sel),
        "regression": guard.regression_labels(sel),
    } or {k: v for k, v in done.items() if k != "peak_gib"} != preflight.read(
        root / "opened.json"
    ):
        raise ValueError("incomplete evidence")
    budget = wsp_harness.PassBook(
        root / "budget.json", plan.digest(meta), plan.BUDGET
    ).load_state()
    for phase, used in budget["runs_used"].items():
        if used > plan.BUDGET[phase]:
            raise ValueError("budget exceeded")
    valid = np.ones((40, 256, 512), dtype=bool)
    library = root / "library"
    masks = {}
    for k, entry in sel["assets"].items():
        obj = search.fetch(library, entry, valid)
        if entry["name"].endswith(".bits"):
            masks[k] = obj
        elif preflight.read(library / (entry["name"] + ".smoke.json")) != {
            "finite": True,
            "sha": entry["sha"],
        }:
            raise ValueError("missing smoke test")
    if sel["blend"]:
        if len(sel["specialists"]) != 3:
            raise ValueError("missing domain")
        if sel["assets"][sel["blend"]]["kept"] != sel["assets"]["shuffle"]["kept"]:
            raise ValueError("wrong control budget")
    practice_scores = {}
    for k, mode in (("natural", "normal"), ("short", "contrast")):
        records, sec = pull(root, "observe", k, practice, {"mode": mode}, {})
        practice_scores[k] = plan.totals(plan.score(records, practice)) | {
            "seconds": round(sec, 4)
        }
    dev_scores = {}
    for k, recipe in sel["recipes"].items():
        records, _ = pull(root, "search", k, dev, recipe, sel["assets"])
        dev_scores[k] = plan.score(records, dev)
    if {k: search.compare(dev_scores["base"], v) for k, v in dev_scores.items()} != sel[
        "dev"
    ]:
        raise ValueError("development results changed")
    for group, key in sel["specialists"].items():
        if not search.specialist_ok(dev_scores[sel["policy"]], dev_scores[key], group):
            raise ValueError("ineligible specialist")
    extra = {}
    scores = {}
    times = {"guard": {}, "regression": {}}
    for k in done["labels"]:
        records, sec = pull(root, "guard", k, test, sel["recipes"][k], sel["assets"])
        scores[k] = plan.score(records, test)
        extra[k] = sensitivity(records, test)
        times["guard"][k] = sec
    old = guard.legacy()
    packed_rows = historical(packed / "direct", old)
    archive = {
        "original": plan.score(historical(baseline, old), old),
        "previous": plan.score(packed_rows, old),
        "formatted": plan.score(packed_rows, old, True),
    }
    old_sec = sum(preflight.read(packed / "direct" / "complete.json")["batches_s"])
    times["regression"].update(
        {"original": None, "previous": old_sec, "formatted": old_sec}
    )
    for k in done["regression"]:
        records = []
        sec = 0
        for g in plan.DOMAINS[:2]:
            part, elapsed = pull(
                root,
                "regression",
                k + "-" + g,
                [q for q in old if q["split"] == g],
                sel["recipes"][k],
                sel["assets"],
            )
            records.extend(part)
            sec += elapsed
        times["regression"][k] = sec
        archive[k] = plan.score(records, old)
    jobs = {(row["phase"], row["operation"]) for row in budget["log"]}
    for phase in ("observe", "search", "guard", "regression"):
        for file in (root / phase).glob("*.json"):
            if file.stem != "branches" and (phase, file.stem) not in jobs:
                raise ValueError("unmetered job")
    bundle = {
        "selection": {
            k: sel[k]
            for k in ("best_edit", "policy", "specialists", "eligible", "blend")
        },
        "guard": scores,
        "regression": archive,
        "times": times,
    }
    summary = report.summarize(bundle)
    overlap = {}
    for group, key in sel["specialists"].items():
        mask = masks[key]
        counts = mask.sum((0, 2))
        overlap[group] = {
            "active_blocks": int(np.count_nonzero(mask.sum(2))),
            "peak_expert_index_share": float(counts.max() / counts.sum()),
            "kept": int(mask.sum()),
        }
        if sel["blend"]:
            overlap[group]["included_in_blend"] = int(
                (mask & masks[sel["blend"]]).sum()
            )
    details = summary | {
        "plan": sel["plan"],
        "selection_sha256": plan.digest(sel),
        "snapshot": meta["snapshot"],
        "revision": snapshot["revision"],
        "budget": budget["runs_used"],
        "budget_limits": plan.BUDGET,
        "practice": practice_scores,
        "trace": preflight.read(root / "observe" / "branches.json"),
        "layers": sel["layers"],
        "policy": bundle["selection"],
        "dev": {k: plan.totals(sc) for k, sc in dev_scores.items()},
        "choice": sel["choice"],
        "guard_sensitivity": extra,
        "peak_gib": done["peak_gib"],
        "library": {
            k: {"kept": int(v.sum()), "sha": edit.packed_id(v)}
            for k, v in masks.items()
        },
        "composition": overlap,
    }
    return details, bundle


def verify(details, items):
    summary = report.summarize(items)
    if (
        any(details[k] != val for k, val in summary.items())
        or details["policy"] != items["selection"]
    ):
        raise ValueError("inconsistent summary")
    if (
        details["revision"] != preflight.REVISION
        or details["budget_limits"] != plan.BUDGET
        or set(details["budget"]) != set(plan.BUDGET)
        or any(details["budget"][k] > v for k, v in plan.BUDGET.items())
    ):
        raise ValueError("bad provenance")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--inputs", type=Path, nargs=3, metavar=("STUDY", "PACKED", "ORIGINAL")
    )
    args = p.parse_args()
    root = args.dest
    if args.inputs:
        d, i = audit(*args.inputs)
        verify(d, i)
        root.mkdir(exist_ok=True, parents=True)
        for name, obj in [("wsp-audit", d), ("wsp-items", i)]:
            path = root / (name + ".json")
            if path.exists() and preflight.read(path) != obj:
                raise ValueError("refuse to replace a different audit")
            full.dump(path, obj)
    d = preflight.read(root / "wsp-audit.json")
    verify(d, preflight.read(root / "wsp-items.json"))
    print("PASS paired WSP evidence", json.dumps(d["decision"]))


if __name__ == "__main__":
    main()
