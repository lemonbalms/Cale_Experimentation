"""Count same-receiver conjunctions without selecting on the intervention outcome."""

import json

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import recombine_data as d
from experiments.cale import recombine_plan as p
from experiments.cale import recombine_report as report
from experiments.cale.causal_stats import check

PROTOCOL = {
    "timing": "While 208b runs, before inspecting any intervention winners. Descriptive only. No changes to the 112 preregistered contrasts or pooled decision.",
    "unit": "One receiver in one layout. All 32 per list, including ties and native errors. Report counts within the same receivers, separately for each side and for both live and fixed together.",
    "steps": [
        "native correct",
        "cross edit uniquely selects the predicted third letter",
        "both observed native and cross donor winners correct and different from that third letter",
        "cross block restores original and keep recovers third letter",
        "aligned edit, block and keep reproduce the same three winners",
        "other-pair cross and aligned plus both cue-only edits preserve original",
    ],
    "limits": "No claim about general reasoning or a unique mechanism. The final count is a conjunction, not a replacement for a matched-control test. Every stage is cumulative.",
}


def collect(scores, gold):
    y, target = gold["original"], gold["swapped"]
    check(
        y.ndim == 3
        and y.shape[1:] == (4, 8)
        and np.array_equal(y[..., np.arange(8) ^ 7], gold["cross"])
        and np.all(
            np.sort(np.stack(list(gold.values())), axis=0)
            == np.arange(4)[:, None, None, None]
        ),
        "answer identity",
    )
    base = d.WIN(scores["base"])
    donor = base[..., np.arange(8) ^ 7]
    wins = {k: d.WIN(z) for k, z in scores.items() if k != "base"}
    edited = wins["queried.cross.edit"]
    switches = [
        base == y,
        edited == target,
        donor == gold["cross"],
        (wins["queried.cross.block"] == y) & (wins["queried.cross.keep"] == target),
        (wins["queried.aligned.edit"] == target)
        & (wins["queried.aligned.block"] == y)
        & (wins["queried.aligned.keep"] == target),
        np.logical_and.reduce([wins[name + ".edit"] == y for name in report.UNCHANGED]),
    ]
    check(len(switches) == len(PROTOCOL["steps"]), "stages")
    return edited, np.logical_and.accumulate(switches)


def paired(trials, layout, gold):
    samples = report.partition(trials, layout, gold["original"])
    return collect(samples, gold)


def counts(stages, y):
    check(stages.shape == (len(PROTOCOL["steps"]), *y.shape), "shape")
    check(not np.any(stages[1:] & ~stages[:-1]), "noncumulative")
    return {
        name: {"total": int(mask.sum()), "remaining": stages[:, mask].sum(1).tolist()}
        for name, mask in (("all", y >= 0), ("left", y < 2), ("right", y >= 2))
    }


def half(seed):
    pred = d.source(seed)[3]
    gold = {
        k: np.asarray(pred[k]).reshape(48, 4, 8)
        for k in ("original", "swapped", "reversed", "cross")
    }
    trials, refs = {}, {}
    for mode in p.MODES:
        trials[mode], refs[mode] = d.half(seed, mode)
    layouts, masks = {}, {}
    for layout in p.LAYOUTS:
        edit, stages = paired(trials, layout, gold)
        masks[layout] = stages
        choices = {k: int((edit == v).sum()) for k, v in gold.items()}
        choices["ties"] = int((edit == 4).sum())
        check(sum(choices.values()) == edit.size, "unaccounted choice")
        layouts[layout] = {
            "choices": choices,
            "steps": counts(stages, gold["original"]),
        }
    return {
        "seed": seed,
        "sources": lab_plan.digest(refs),
        "layouts": layouts,
        "live_and_fixed": counts(masks["live"] & masks["fixed"], gold["original"]),
    }


def build():
    check(
        preflight.read(p.ROOT / "recombine-joint-plan.json") == PROTOCOL, "plan drift"
    )
    return {"protocol": PROTOCOL, "halves": [half(s) for s in p.SEEDS]}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
