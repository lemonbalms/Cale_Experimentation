"""Does the activated pathway also depend on a fixed set of output weights?"""

from experiments.cale import causal_heads as heads
from experiments.cale import causal_order as order
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "weight-9"
SEED = 280048
LOCK = "723568ba8cde0c4c78a818b8c1a0a369e725d4f3e1d5dffc94901e4dbe703380"
GROUPS = ("en", "ko", "python", "copy", "compare")
ARMS = (
    "base",
    "one",
    "other",
    "scaled_one",
    "set",
    "controls",
    "scaled_set",
    "permuted",
    "repaired",
    "noop",
)
RULES = {
    "revision": preflight.REVISION,
    "layer": 21,
    "seed": SEED,
    "selection": LOCK,
    "arms": list(ARMS),
    "test": "No activation donor. During ordinary prefill, replace the 21st-index linear attention output matrix on all positions with independently edited copies. Disable original columns for selected lead value head and its matched control or all four and controls. Compare with controls of equal Frobenius perturbation. Permute the lead head's columns by one to preserve norms. Reinsert its saved block and require exact clean recovery.",
    "items": "48 new lists. Two balanced index questions per language on each list. First panel indices 1 and 2 from right, second panel 3 and 4. Python, literal copying and min/max control tasks share numbers and choices.",
    "measure": "Gold minus mean of three distractor logits, change in number correct, paired list bootstrap 10000 draws stratified by panel. Per language report original separation and per-panel losses. Require original > chance on both panels, positive loss on both panels, lower 95% bound above zero vs base and both controls, and at least one net lost answer per language.",
    "specificity": "Independently test lead and set. Call selective only when the weight criterion holds on both languages and lower 95% bound of each language's loss minus each nonordinal loss (copy, compare) is positive. Python is an alternate ordinal format, report separately. Avoid inferring storage or unique necessity.",
}


def items():
    # Lists from the previous regimes must never leak into confirmation.
    old = {
        tuple(sorted(r["options"]))
        for seed in (280038, 280041, 280042, 280043, 280044, 280045, 280046, 280047)
        for r in order.items(seed)
    }
    data = []
    for r in order.items(SEED):
        if r["lang"] != "en" or r["u"] != 1 or r["order"] != "after":
            continue
        v = r["list"]
        check(tuple(sorted(r["options"])) not in old, "old list")
        k = r["k"] + 2 * r["panel"]
        y = v[-k]
        target = min(v) if r["k"] == 1 else max(v)
        kind = "smallest" if r["k"] == 1 else "largest"
        prompts = {
            "en": f"Which value is {k} places from the right, counting the rightmost value as 1?\nNumbers: {v}",
            "ko": f"오른쪽부터 세어 {k}번째인 숫자를 찾아 줘. 맨 오른쪽 수가 첫째야.\n숫자 목록: {v}",
            "python": f"values = {v}\nprint(values[-{k}])",
            "copy": f"Choose the entry equal to {y}.\nNumbers: {v}",
            "compare": f"Which is the {kind} value?\nNumbers: {v}",
        }
        for g, q in prompts.items():
            answer = target if g == "compare" else y
            data.append(
                {
                    "id": f"w-{r['block']:02}-{k}-{g}",
                    "block": r["block"],
                    "panel": r["panel"],
                    "group": g,
                    "question": q,
                    "options": r["options"],
                    "gold": r["options"].index(str(answer)),
                    "list": v,
                    "k": k,
                }
            )
    check(len({r["question"] for r in data}) == len(data) == 480, "duplicate question")
    return data


def contract():
    return RULES | {"items": lab_plan.digest(items())}


def subsets(lock):
    check(lab_plan.digest(lock) == LOCK, "wrong discovery")
    heads.interventions(lock)
    a, b = lock["chosen"], lock["control"]
    return {"one": a[:1], "other": b[:1], "set": a, "controls": b}
