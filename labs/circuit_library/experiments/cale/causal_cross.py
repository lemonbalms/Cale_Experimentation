"""Factorial relabeling and reordering on exactly the same lists and text."""

from experiments.cale import causal_link as link
from experiments.cale import causal_weight as weight
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "cross-16"
SEED = 280055
ARMS = (
    "base",
    "local",
    "future",
    "foreign",
    "both",
    "same",
    "delta",
    "rotate",
    "full",
    "stop",
    "repair",
    "noop",
)
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "arms": list(ARMS),
    "design": "48 fresh lists per language. Cross displayed label order ABCD or DBCA with physically swapping the first and last numbers, the two targets. Hold B,C fixed. Test each ordinal and both template panels; one fixed record ID. Every eight-row block crosses label, order and ordinal in that order, last varying fastest.",
    "source": "Natural run through layer 20. At layer 21, transplant only the space before first option digits, pass receiver K heads 13-15, only emit selected four receiver value heads. Local flips ordinal, future also flips number order, foreign flips label and ordinal, both flips all, same flips only label. Delta adds ordinal difference from opposite layout to native space. Rotate in normalized key tangent plane as in link-15. Full retains all receiver scan changes from local, stop restores these three keys, repair restores full.",
    "checks": "Require exact equality for donor space across future values, local=future, foreign=both and repair=full. Rotation relative length error <5% per example. Pooled original >25%, preference >0 for both first-label groups per language. All tests per language.",
    "tests": "First, require local minus absolute rotation, full minus stop, local, each positive in two panels, both directions and each letter group, with paired lower 95% bound >0 overall. Then require foreign minus same and delta to meet these same sign and CI conditions. Finally contrast local effects A minus D within each list, overall CI lower >0 and both panels and directions positive. Report difference separately from transfer. 10000 paired list bootstrap draws stratified on panel. Do not infer value identity vs ordinal identity from these prompts alone.",
}


def text(r):
    labels = "ABCD" if r["id"].split("-")[1] == "A" else "DBCA"
    return (
        r["question"]
        + "\n"
        + "  ".join(f"{k}) {r['options']['ABCD'.index(k)]}" for k in labels)
        + "\nAnswer with one letter only."
    )


def build():
    raw = link.fresh(SEED, link.SEED)
    data = []
    for i in range(0, len(raw), 4):
        for label in ("A", "D"):
            for flip in (0, 1):
                for r in raw[i : i + 4]:
                    a, b, c, d = map(str, r["list"])
                    middle = [a, b] if r["block"] % 2 else [b, a]
                    targets = [d, c] if flip == (label == "D") else [c, d]
                    opt = [targets[0], *middle, targets[1]]
                    name = f"cross-{label}-{flip}-{r['id']}"
                    data.append(
                        dict(
                            r,
                            id=name,
                            letter=label,
                            flip=flip,
                            options=opt,
                            gold=opt.index(str(r["list"][-r["k"]])),
                        )
                    )
    return data


def rows():
    return [r for r in build() if r["u"] == 1]


def contract():
    data = rows()
    check(len(data) == 768, "layout size")
    return RULES | {
        "rows": lab_plan.digest(data),
        "prompts": lab_plan.digest([text(r) for r in data]),
    }
