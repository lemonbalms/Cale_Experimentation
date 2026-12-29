"""Donor-free necessity test of the cross-language key direction."""

from experiments.cale import causal_axis as axis
from experiments.cale import causal_axis_lock as lock
from experiments.cale import causal_chunk as chunk
from experiments.cale import causal_length as length
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "natural-23"
SEED = 280063
PREVIOUS = (length.SEED, chunk.update.SEED, axis.FIT, axis.TEST, chunk.SEED)
weight = chunk.weight
FORMS = ("short_order", "short_copy", "long_order", "long_copy")
MODES = ("drop", "flip")
DIRECTIONS = ("a", "b", "c", "d")
ARMS = (
    "base",
    "noop",
    "restore",
    *MODES,
    *(m + "_" + d for m in MODES for d in DIRECTIONS),
)
RULES = {
    "seed": SEED,
    "selection": weight.LOCK,
    "model": preflight.REVISION,
    "axis": lock.SELECTION,
    "arms": list(ARMS),
    "fit": "Freeze foreign axis 1 from axis-21. Using the same disjoint fit lists, estimate each recipient language's mean latitude asin(unit natural K15 dot foreign axis) across the 192 right-count examples. No test data or answer labels used to calibrate.",
    "design": "48 fresh list pairs. Right-count rank 1 vs 2 and direct lookup of the identical number, same four answers, two templates, lengths 4 and 5, two languages. All edits use only current key, language and locked fit. No donor at evaluation.",
    "operation": "At layer 21 K15 of first option digit, replace latitude with its center or reflect it across center, preserving longitude and raw norm. Restore by adding back the removed angle and reconstructing the vector. Require exact raw and score restoration and no-op. Do not restrict downstream computation.",
    "controls": "At each dose use two orthogonal Gaussian probes (fixed seed 280063) projected off the current key and foreign axis, each with both signs, with identical angular step. Require each post-rounding chord discrepancy <=0.006 and absolute latitude error <=0.006. Save diagnostics for every input.",
    "analysis": "Effect is change in opposite minus correct margin. Require baseline >25% and mean correct advantage >0 for each recipient form per language. Use 10000 paired-list draws stratified by template. Primary: positive paired 95% lower bound, both ranks, templates and lengths positive for drop and drop minus mean signed control. Require same for flip and flip minus control for dose replication. Strong control separately tests both against mean absolute control. Report flip minus drop, correct counts, natural signed angle separation.",
    "specificity": "Assess only after primary and dose, requiring absolute baseline accuracy gap <=10 percentage points vs paired copy overall, plus same signed criteria for order minus copy control-adjusted shifts for both doses in each language. All cross-language conclusions require both languages. No inference of sole or universal necessity.",
}


def inputs(seed, *prior):
    rows = length.inputs(seed, *PREVIOUS, *prior)
    out = []
    for j in range(0, len(rows), 4):
        pair = rows[j + 2 : j + 4]
        for task in ("order", "copy"):
            for r in pair:
                form = r["form"].split("_")[0] + "_" + task
                parts = r["question"].splitlines()
                if task == "copy":
                    target = r["list"][-r["k"]]
                    phrases = {
                        "ko": (
                            f"보기에서 숫자 {target}에 해당하는 항목을 고르세요.",
                            f"다음 수와 같은 보기를 고르세요. {target}",
                        ),
                        "en": (
                            f"Which option matches the number {target}?",
                            f"Select the entry equal to {target}.",
                        ),
                    }
                    parts[1] = phrases[r["lang"]][r["panel"]]
                out.append(
                    dict(
                        r, question="\n".join(parts), form=form, id=task + "-" + r["id"]
                    )
                )
    check(len(out) == 768 and len({r["id"] for r in out}) == 768, "wrong pairs")
    return out


def rows():
    return inputs(SEED)


def digest(rows):
    return lab_plan.digest([rows, [lab_plan.text(r) for r in rows]])


def contract():
    return RULES | {"fit_rows": digest(axis.fit_rows()), "test_rows": digest(rows())}
