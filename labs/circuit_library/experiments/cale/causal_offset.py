"""Fit the difference between last and penultimate without test scores."""

from experiments.cale import causal_lag as prior
from experiments.cale import causal_notation as notation
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "offset-44"
SEED = 280085
project = prior.project
weight = project.weight
factor = project.fit.factor
FORMS = project.FORMS
STYLES = ("original_right", "original_left", "new_right", "new_left")
HISTORY = tuple(range(280077, 280085))
RULES = {
    "seed": SEED,
    "model": preflight.REVISION,
    "selection": weight.LOCK,
    "basis": project.LOCK,
    "design": "48 fresh four-number lists. Korean and English. Original and new phrasing crossed with equivalent 1/2 from right versus 4/3 from left. Two templates per wording, 24 lists each. Each style crossed with original and reversed final two in source, both ranks. All four displayed options fixed. Record all 4 final-digit outputs at L21 H30/31 before projection. No answer scores.",
    "fit": "Take basis-36 first axis trained in the opposite language, never refit. d = projection at last value minus projection at penultimate value, regardless of requested rank. Per language, style and panel freeze mean d over 24 lists x 2 orders x 2 ranks. Offsets only, no validation labels or accuracy. Use the full correction -offset/2 at last and +offset/2 at penultimate. A diagnostic with known source roles, never a blind solver.",
}


def prompt(lang, panel, k, style):
    left = style.endswith("left")
    if style.startswith("original"):
        return notation.phrase(lang, panel, k, "left" if left else "digit")
    idx = 5 - k if left else k
    if lang == "ko":
        side = "왼쪽" if left else "오른쪽"
        return (
            f"{side}부터 세어 {idx}번째 수를 골라 주세요.",
            f"목록의 {side}에서 {idx}번째 숫자를 찾으세요.",
        )[panel]
    side = "left" if left else "right"
    return (
        f"Count from the {side} and choose item {idx}.",
        f"Locate number {idx} counting from the {side} of the list.",
    )[panel]


def fresh(seed, *extra):
    raw = project.fit.fresh(seed, *HISTORY, *extra)
    data = []
    for x in raw[::8]:
        for n, style in enumerate(STYLES):
            for swap in (0, 1):
                seq = list(x["list"])
                if swap:
                    seq[2:] = seq[2:][::-1]
                for k in (1, 2):
                    parts = x["question"].splitlines()
                    parts[1] = prompt(x["lang"], x["panel"], k, style)
                    parts[2] = parts[2].replace(", ".join(x["list"]), ", ".join(seq))
                    slot = x["options"].index(seq[-k])
                    row = dict(
                        x,
                        id=f"{seed}-{style}-{x['block']}-{x['lang']}-{swap}-{k}",
                        k=k,
                        style=style,
                        form=FORMS[(n % 2) * 2 + swap],
                        list=seq,
                        reverse=bool(swap),
                        slot=slot,
                        gold=slot,
                        matched=seq[-k],
                        index=5 - k if style.endswith("left") else k,
                        question="\n".join(parts),
                    )
                    check(
                        row["letters"] == "ABCD"
                        and ", ".join(seq) in row["question"]
                        and row["candidate"][slot],
                        "wrong order",
                    )
                    data.append(row)
    check(len(data) == 1536 == len({a["id"] for a in data}), "incomplete crosses")
    return data


def rows():
    return fresh(SEED)


def contract():
    data = rows()
    return RULES | {"rows": lab_plan.digest([data, [factor.render(r) for r in data]])}
