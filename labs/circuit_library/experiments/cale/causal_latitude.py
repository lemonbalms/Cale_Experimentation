"""Test center shift versus readout reversal on exactly matched new prompts."""

import json
import math
import random
from pathlib import Path

from experiments.cale import causal_kernel as previous
from experiments.cale import causal_natural as natural
from experiments.cale import causal_natural_lock as fixed
from experiments.cale import causal_wording as wording
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "latitude-27"
SEED = 280067
weight = natural.weight
ANGLE = 0.20
FORMS = ("short_a", "short_b", "long_a", "long_b")
ARMS = (
    "base",
    "noop",
    "restore",
    "fixed",
    "adaptive",
    "fixed_flip",
    "adaptive_flip",
    "plus",
    "minus",
    "ap",
    "am",
    "bp",
    "bm",
)
RULES = {
    "model": preflight.REVISION,
    "seed": SEED,
    "selection": weight.LOCK,
    "center": fixed.CENTER,
    "arms": list(ARMS),
    "angle": ANGLE,
    "motivation": "On wording-24, Korean wording A had rank 1 and rank 2 on the same side of the fixed center. No claim of reversal without a signed response test.",
    "design": "48 disjoint new list pairs. Each list appears with both wording-24 ordinal templates, two languages, lengths 4 and 6, rank 1 vs 2 from right, same answers. No test labels or paired activations used for any intervention.",
    "calibration": "Keep the same cross-language axis. For each recipient language and template, add the unlabeled mean natural latitude offset of all its wording-24 ordinal items to the fixed center. Freeze before scoring. Use only stored angles, no scores. Compare projection to fixed or calibrated center and reflection about each.",
    "causality": "At the first option digit change K15 latitude by plus or minus 0.20 rad. Two orthogonal tangent controls on both signs, same seed as natural-23. Require max post-rounding chord mismatch <=0.006. Score half of the plus minus minus contrast on preference for rank 2 over rank 1. For each language and template require raw contrast and contrast minus mean absolute control contrasts positive with lower paired 95% >0 and positive per rank and length. 10000 paired list draws stratified by original layout halves. Baseline >25% and positive preference in every form. Check exact score restoration and original key reconstruction.",
    "recentering": "Target KO A only. Confirm rank 2 lies below old center and above new one and rank 1 below both, with signed pooled lower bounds >0 and positive per length for prescribed sign. A previous center error explains response failure only if geometry holds AND both adaptive interventions worsen correct preference with lower 95% above zero and positive at both ranks and lengths, and adaptive minus fixed worsens rank 2 preference for both doses with same bounds and length criteria. Compare both wording templates and both languages descriptively even if this fails. Distinguish a causal axis from a universal readout.",
}


def fit(out):
    groups = {(g, t): [] for g in ("ko", "en") for t in (0, 1)}
    rows = wording.rows()
    for shard in weight.order.SHARDS:
        block = [r for r in rows if r["block"] % 3 == int(shard)]
        rec = preflight.read(out / f"part-{shard}.json")
        check(rec["rows"] == lab_plan.digest(block), "wrong calibration sample")
        offsets = [x for d in rec["diagnostics"] for x in d["offset"]]
        for r, v in zip(block, offsets, strict=True):
            if r["form"].endswith("order"):
                groups[r["lang"], r["panel"]].append(v)
    check(all(len(v) == 48 * 2 for v in groups.values()), "incomplete calibration")
    return {
        g: [math.fsum(groups[g, t]) / len(groups[g, t]) for t in (0, 1)]
        for g in ("ko", "en")
    }


def rows():
    base = natural.inputs(
        SEED, natural.SEED, wording.SEED, previous.timing.SEED, previous.SEED
    )
    text = {
        (r["lang"], r["panel"], r["k"]): r["question"].splitlines()[1]
        for r in wording.rows()
        if r["form"].endswith("order")
    }
    rng = random.Random(SEED)
    extra = {}
    out = []
    for r in base:
        t = int(r["form"].endswith("copy"))
        form = r["form"].split("_")[0] + ("_b" if t else "_a")
        seq = r["list"]
        if len(seq) > 4:
            k = r["block"]
            if k not in extra:
                extra[k] = rng.choice(
                    [i for i in range(10, 100) if i // 10 not in {x // 10 for x in seq}]
                )
            seq = [extra[k], *seq]
        q = r["question"].splitlines()
        q[1] = text[r["lang"], t, r["k"]]
        q[2] = q[2].replace(str(r["list"]), str(seq))
        out.append(
            dict(
                r,
                form=form,
                template=t,
                list=seq,
                question="\n".join(q),
                id=f"angle-{form}-" + r["id"],
            )
        )
    return out


def contract():
    return RULES | {
        "rows": natural.digest(rows()),
        "fit": lab_plan.digest(
            preflight.read(Path(__file__).with_name(NAME) / "offsets.json")
        ),
    }


if __name__ == "__main__":
    path = Path(__file__).with_name(NAME)
    path.mkdir(exist_ok=True)
    offsets = fit(path.parent / wording.NAME)
    with (path / "offsets.json").open("x") as f:
        print(json.dumps(offsets, indent=2), file=f)
    print(offsets)
