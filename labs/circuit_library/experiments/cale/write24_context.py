"""Check all four settings of the realized attention and expert additions per input."""

import json

import numpy as np

from experiments.cale import lab_plan, match_data, match_plan, match_report, preflight
from experiments.cale import write24_plan as p
from experiments.cale import write24_report as primary
from experiments.cale.causal_stats import check
from experiments.cale.tandem_report import WIN

DESIGN = "676cd7de4d23569f47e31c0622e7aa50bf749be111bdb1534d82933c54f745a7"


def counts(mask):
    return {
        "inputs": int(mask.sum()),
        "lists_any": int(mask.any(axis=(1, 2)).sum()),
        "lists_all": int(mask.all(axis=(1, 2)).sum()),
    }


def examine(scores, truth, rival, ids):
    check(
        truth.shape == rival.shape == ids.shape
        and truth.ndim == 3
        and scores.shape == (8, *truth.shape, 4)
        and np.isfinite(scores).all()
        and np.all((truth >= 0) & (truth < 4))
        and np.array_equal(truth ^ 1, rival),
        "invalid factorial data",
    )
    win = WIN(scores)
    flips = (win[::2] == truth) & (win[1::2] == rival)
    switches = (win[0] == truth) & (win[7] == rival)
    endpoints = flips[0] & flips[3]
    stable = flips.all(axis=0)
    failures = endpoints & ~stable
    # Most significant bit is the first context, with A and E both native.
    code = np.einsum("i,i...->...", np.array([8, 4, 2, 1]), flips)
    patterns = np.bincount(code.ravel(), minlength=16)
    check(
        patterns[15] == stable.sum()
        and patterns.sum() == truth.size
        and not (endpoints & ~switches).any(),
        "bad partitions",
    )
    examples = {}
    for tag, mask in (("stable", stable), ("interior_failure", failures)):
        if mask.any():
            loc = np.unravel_index(mask.argmax(), truth.shape)
            examples[tag] = {
                "id": str(ids[loc]),
                "original": int(truth[loc]),
                "exchanged": int(rival[loc]),
                "winners": win[(slice(None), *loc)].tolist(),
                "scores": scores[(slice(None), *loc)].tolist(),
            }
    result = {
        "total": truth.size,
        "switches": counts(switches),
        "endpoints": counts(endpoints),
        "all_four": counts(stable),
        "interior_failure": counts(failures),
        "patterns": {f"{k:04b}": int(v) for k, v in enumerate(patterns)},
        "winner_changes": {
            part: {
                f"m{i}-m{i + bit}": int((win[i] != win[i + bit]).sum())
                for i in range(8)
                if not i & bit
            }
            for bit, part in zip((1, 2, 4), p.PARTS, strict=True)
        },
        "examples": examples,
    }
    return result, stable


def group_report(group, audit, verdict, baseline):
    previous, labels, records = match_data.gather(group, p.MODE, baseline)
    check(records == audit["groups"][group]["inputs"][p.MODE], "parent changed")
    x, refs = primary.gather(group, previous, records, lab_plan.digest(audit))
    check(refs == verdict["sources"], "trial changed")
    truth, rival = labels[:2]
    rows = [r for s in match_plan.COHORTS[group] for r in match_plan.generate(s)]
    ids = np.array([r["id"] for r in rows]).reshape(truth.shape)
    check(len(set(ids.ravel())) == truth.size == 3072, "duplicate rows")
    output = {}
    for view, pos in zip(
        match_report.VIEWS, [slice(None), slice(1), slice(1, 2)], strict=True
    ):
        layouts = {}
        shared = np.ones_like(truth[:, pos], dtype=bool)
        for layout in match_plan.LAYOUTS:
            scores = np.stack(
                [x[primary.key(layout, f"m{i}")][:, pos] for i in range(8)]
            )
            report, stable = examine(scores, truth[:, pos], rival[:, pos], ids[:, pos])
            if view == "pooled":
                parent = verdict["layouts"][layout]
                check(
                    report["switches"]["inputs"] == parent["switches"]
                    and report["endpoints"]["inputs"] == parent["pass_and_cut"],
                    "primary counts changed",
                )
            layouts[layout] = report
            shared &= stable
        output[view] = {"layouts": layouts, "intersection": counts(shared)}
    return output


def build():
    read = lambda name: preflight.read(match_plan.ROOT / name)
    plan = read("write24-context-plan.json")
    audit = read("match-audit.json")
    verdict = read("write24-audit.json")
    p.parent_gate(audit)
    check(
        DESIGN == lab_plan.digest(plan)
        and verdict["audit"] == lab_plan.digest(audit)
        and verdict["plan"] == lab_plan.digest(p.PLAN),
        "changed design or parent",
    )
    baseline = match_report.verified()
    return {
        "plan": DESIGN,
        "primary": lab_plan.digest(verdict),
        "groups": {
            g: group_report(g, audit, verdict["groups"][g], baseline[g])
            for g in match_plan.COHORTS
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(), allow_nan=False, separators=(",", ":")))
