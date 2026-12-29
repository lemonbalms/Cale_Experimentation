"""267/268. A reusable one-coordinate writer and the path of its induced effect."""

import json
import random
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from experiments.cale import lab_plan, preflight
from experiments.cale import pivot_edge as edge
from experiments.cale.causal_stats import check

dial = edge.last
ROOT = dial.ROOT
GROUPS = ("267", "268")
SEEDS = (280619, 280631)
GOALS = ("first", "last")
ROUTES = {
    "tail": tuple(range(11, 18)),
    "seps": (1, 2, 4, 5, 7, 8, 10),
    "all": tuple(range(18)),
}
LEVELS = {"small": 0.125, "medium": 0.25, "large": 0.375, "set": 0.5}
OPERATIONS = (
    *LEVELS,
    "plus",
    "minus",
    "post19",
    "post27",
    *(d + "_" + t for t in ROUTES for d in ("send", "hold")),
)
TAGS = ("clean", "undo", "mid", "swap") + tuple(
    t + "." + op for t in GOALS for op in OPERATIONS
)
I = {k: i for i, k in enumerate(TAGS)}
BASIS = "6d9dbe38a75052d5b076df694d22d24de130303161143ceac69e4c59e82c98fb"


def panels():
    seen = {
        frozenset(w)
        for group in (
            dial.TASK.sample(),
            *dial.previous.panels(),
            *dial.panels(),
            *edge.panels(),
        )
        for w in group
    }
    out = []
    for seed in SEEDS:
        rng = random.Random(seed)
        group = []
        while len(group) < 96:
            w = "".join(rng.sample(dial.TASK.ABC[:-4], 4))
            if frozenset(w) not in seen:
                seen.add(frozenset(w))
                group.append(w)
        out.append(group)
    return out


PLAN = {
    "parent": lab_plan.digest(dial.PLAN),
    "fit": BASIS,
    "input": panels(),
    "tags": TAGS,
    "targets": LEVELS,
    "receivers": ROUTES,
    "layers": edge.LINEAR,
    "design": "Two fresh 96-list Korean cohorts. Test left/right only. Keep failed lexical results. Recompute and hash the fixed WXYZ anchor from 263. Save only the unnormalized direction and scalar midpoint projection in private storage. Reload from disk. Set the centered coefficient at layer 15 to +/-0.5 without recipient labels or partner states. Check 40-layer undo by returning the saved BF16 difference. Dose levels descriptive.",
    "controls": "Retain both equal-length orthogonal rotations of each actual requested change before rounding. Check switched and unchanged endpoints separately. Gate each group and both directions separately. Absolute strict winner rate >0.5 and strongest rival margin >0. Paired comparisons >0. Reuse the 260 anchors for the pre-letter cuts at 19 and 27. At 20,21,22,24,25,26 replace attention outputs either at seven tail tokens or seven delimiter positions. Send into clean from set, hold in set with clean. Reset all pre-letter states to clean after 27 on all path arms.",
    "tests": "Writer requires target wins and gaps in unchanged and switched cases. On reversals beat clean, both orthogonal controls and opposite write. Require native and both writes jointly on over half per direction. Repeat at post27. Test post27 over post19. Require send_tail absolute, over clean, send_seps and hold_tail. Hold_tail must restore original above 0.5 and beat post27 and hold_seps. Require joint native, set, post27, send and hold on >0.5 per direction. Full linear swaps descriptive. No conditional success without passing writer.",
    "limits": "One-sided 0.025/256 family, exact discrete and two sets of 1.2M stratified margin draws. Require both lower and every consecutive 24-list stratum to exceed threshold. Both directions and both panels must pass.",
}


def prepare(tok):
    anchor, meta0 = dial.TASK.tensors(tok, [], (dial.ANCHOR,))
    check(meta0 == dial.inputs()["base"], "anchor tokens")
    seqs = []
    meta = []
    for words, items in zip(panels(), edge.r.prior.SPLITS, strict=True):
        rows, spec = dial.TASK.tensors(tok, words, (items[1],))
        e = spec["start"][0]
        check(
            spec["letters"] == list(range(32, 58))
            and spec["start"] == [e, e]
            and spec["length"] == [e + 18, e + 18],
            "layout",
        )
        seqs.append(rows)
        meta.append(spec)
    return (
        anchor[dial.TASK.DONOR],
        seqs,
        {"base": meta0, "plan": lab_plan.digest(PLAN), "meta": meta},
    )


def inputs():
    obj = preflight.read(ROOT / "pivot-writer-inputs.json")
    check(
        obj["plan"] == lab_plan.digest(PLAN) and obj["base"] == dial.inputs()["base"],
        "input",
    )
    for x, words in zip(obj["meta"], panels(), strict=True):
        check(x["items"] == lab_plan.digest(words), "sample")
    return obj


def metadata(job):
    return {
        "plan": lab_plan.digest(PLAN),
        "job": job,
        "inputs": lab_plan.digest(inputs()),
        "words": [w for group in panels() for w in group[job::3]],
    }


def pair(x, op, field, keep=False):
    return np.column_stack(
        [x[GOALS[t if keep else 1 - t] + "." + op][field][:, t] for t in range(2)]
    )


def chains(x):
    clean = x["clean"]["native"]
    end = clean * pair(x, "set", "other") * pair(x, "set", "native", True)
    cut = clean * pair(x, "post27", "other") * pair(x, "post27", "native", True)
    route = (
        clean
        * pair(x, "set", "other")
        * pair(x, "post27", "other")
        * pair(x, "send_tail", "other")
        * pair(x, "hold_tail", "native")
    )
    return {"set": end, "post27": cut, "route": route}


def terms(x):
    out = {}

    def add(key, op, vs, original=False, keep=False):
        for m, field, limit in (
            ("wins", "native" if original else "other", 0.5),
            ("margin", "gap" if original else "target_gap", 0),
        ):
            a = pair(x, op, field, keep)
            if vs != "abs":
                a = a - (
                    x["clean"][field]
                    if vs == "clean"
                    else pair(
                        x, "set" if vs == "opposite" else vs, field, vs == "opposite"
                    )
                )
            for t in range(2):
                out[f"{key}.{op}-{vs}.{int(keep)}.{t}.{m}"] = (
                    a[:, t],
                    limit if vs == "abs" else 0,
                )

    for marker in ("set", "post27"):
        for k in ("abs", "clean", "plus", "minus", "opposite"):
            add(marker, marker, k)
        add(marker, marker, "abs", True, True)
    add("later", "post27", "post19")
    for k in ("abs", "clean", "send_seps", "hold_tail"):
        add("route", "send_tail", k)
    for k in ("abs", "post27", "hold_seps"):
        add("route", "hold_tail", k, True)
    for name, ok in chains(x).items():
        for t in range(2):
            out[f"{name}.chain.{t}.wins"] = (ok[:, t], 0.5)
    check(len(out) == 86, "family")
    return out


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        _, _, info = prepare(preflight.check_tokenizer(Path(sys.argv[1])))
    print(json.dumps(info, indent=2))
