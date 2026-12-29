"""Decouple the queried ordinal from the value by reversing a list pair."""

from experiments.cale import causal_cross as cross
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "binding-17"
SEED = 280056
ARMS = (
    "base",
    "full",
    "solo",
    "stop",
    "repair",
    "rotate",
    "relist",
    "keep",
    "foreign",
    "same",
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "prompt": "48 new lists x 2 languages x 2 first letters (ABCD and DBCA) x 2 last-pair orders x both ordinals. The set of choices and displayed number order stay fixed within each list. Half the lists per template have the two candidate targets at the physical ends; half in the middle. The status of the first option is descriptive.",
    "path": "Natural prefix through 20. Layer 21 only, exchange the space state and route just receiver keys 13-15 on the first three receiver positions, emitting only the four previously fixed heads. Full flips ordinal. Solo flips ordinal via key 15 on first receiver token only. Stop restores this key at this position in Full. Repair puts it back. Rotate matches normalized displacement length on that single key within 5%, original dtype.",
    "donors": "Through the single key at that single position, flip only list order (relist changes target value without changing ordinal), flip list order and ordinal together (keep preserves target value), or use other first letter with changed or same ordinal. Verify full=repair and exact equality outside intervention window.",
    "analysis": "Per language require original preference positive and >25% correct. Require solo and full minus stop both positive with lower 95% bound >0, and positive by ordinal, template and starting letter. Require at least half full on each template. Report selectivity separately, requiring solo minus abs rotate positive with lower 95% bound >0 and positive per ordinal, template and letter. For changed lists contrast relist minus keep. Positive favors value, negative favors ordinal. Require paired 95% interval excluding zero and same sign per ordinal, template and starting letter, and positive raw effect (relist if positive, keep if negative). No semantic claim unless the single-key route also passes for both languages. Other contrasts descriptive. 10000 stratified paired list draws.",
}

text = cross.text


def build():
    raw = cross.link.fresh(SEED, cross.link.SEED, cross.SEED)
    out = []
    for i in range(0, len(raw), 4):
        for label in ("A", "D"):
            for rev in (0, 1):
                for r in raw[i : i + 4]:
                    v = r["list"]
                    a, b, c, d = v
                    block = r["block"]
                    target = [d, c] if (block // 2) % 2 == 0 else [c, d]
                    ends = block % 2 == 0
                    shown = (
                        [target[0], a, b, target[1]]
                        if ends
                        else [a, target[0], target[1], b]
                    )
                    order = "ABCD" if label == "A" else "DBCA"
                    opt = [str(shown[order.index(k)]) for k in "ABCD"]
                    changed = [a, b, d, c] if rev else v
                    question = r["question"].replace(str(v), str(changed))
                    out.append(
                        dict(
                            r,
                            id=f"binding-{label}-{rev}-{r['id']}",
                            list=changed,
                            question=question,
                            options=opt,
                            letter=label,
                            reverse=rev,
                            ends=ends,
                            gold=opt.index(str(changed[-r["k"]])),
                        )
                    )
    return out


def rows():
    return [r for r in build() if r["u"] == 1]


def contract():
    data = rows()
    check(len(data) == 768, "layout size")
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([text(r) for r in data]),
    }
