"""Explicit letter-vs-slot design. Preserve the prompts, truth and behavioral hypotheses separately."""

from pathlib import Path

from experiments.cale import binding_plan as p
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
TRAIN = 280276
HELD = (280278, 280279)
SEEDS = dict(
    zip((TRAIN, *HELD), ("legend-190", "legend-191", "legend-192"), strict=True)
)
FORMATS = ("plain", "guide", "key", "arrow", "tag", "lookup")
MASKS = {
    "label": 2,
    "slot": 6,
    "value": 12,
    "rank": 9,
    "standard": 4,
    "particle": 1,
    "source": 8,
}
TAIL = [74455, 198, 248068, 248069]
SCREEN = {
    "revision": preflight.REVISION,
    "seed": TRAIN,
    "forms": list(FORMATS),
    "selection": "Compare native behavior for six renderings on all 48 discovery lists. Maximize min(min_c-36,min_pair-32) across the two endings, both list orders, both label layouts, both number placements and particles, pairs label, slot, standard and particle. Break ties by total tracked then declared order. No test scoring before freeze.",
    "masks": MASKS,
    "purpose": "Behavior hypothesis: track first for 에서 and last for 부터. True answer always last. All original rows kept. No output snippets or hints about the correct number.",
}


def render(r, form):
    check(form in FORMATS, "invalid format")
    z = list(zip(r["letters"], r["options"], strict=True))
    options = "  ".join(f"{c}) {n}" for c, n in z)
    ask = "Answer with one letter only."
    if form == "guide":
        ask = "Match the number to its printed letter, regardless of order. " + ask
    if form == "key":
        options = "  ".join(f"{c} = {n}" for c, n in z)
    if form == "arrow":
        options = "  ".join(f"{n} → {c}" for c, n in z)
    if form == "tag":
        options = "  ".join(f"[{c}] {n}" for c, n in z)
    if form == "lookup":
        options = "\n".join(f"{n} : {c}" for c, n in z)
        ask = "해당 숫자 옆의 알파벳 한 글자로 답하세요."
    text = r["question"] + "\n" + options + "\n" + ask
    if form == "plain":
        check(text == p.g.prompts.render(r), "different historical reference")
    return text


def prompts(rows, form):
    return [render(r, form) for r in rows]


def encoded(rows, form, tok):
    words = prompts(rows, form)
    ids = [
        tok.apply_chat_template(
            [{"role": "user", "content": s}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        )
        for s in words
    ]
    sites = []
    for i in range(0, len(rows), 16):
        z = ids[i : i + 16]
        check(
            len({len(x) for x in z}) == 1 and all(x[-4:] == TAIL for x in z),
            "length or chat tail",
        )
        edits = {}
        for bit in (1, 2, 4, 8):
            diffs = [
                [
                    j
                    for j, (a, b) in enumerate(zip(z[t], z[t ^ bit], strict=True))
                    if a != b
                ]
                for t in range(16)
            ]
            check(all(d == diffs[0] for d in diffs) and diffs[0], "moving edit")
            edits[str(bit)] = diffs[0]
        flat = [j for indices in edits.values() for j in indices]
        check(
            len(set(flat)) == len(flat)
            and len(edits["1"]) == 1
            and len(edits["2"]) == 2,
            "mixed edits",
        )
        check(
            [tok.decode([x[edits["1"][0]]]) for x in z[:2]] == ["에서", "부터"],
            "particle",
        )
        for j in edits["2"]:
            for k in range(0, 16, 4):
                a, b = (tok.decode([z[t][j]]) for t in (k, k ^ 2))
                diffs = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
                check(len(diffs) == 1 and all(x in "ABCD" for x in diffs[0]), "letter")
        sites.append({"length": len(z[0]), "positions": edits})
    return ids, {
        "prompts": lab_plan.digest(words),
        "tokens": lab_plan.digest(ids),
        "sites": sites,
    }


def history():
    from experiments.cale import l38_plan as past
    from experiments.cale.region_audit import include

    seen = past.prior.history()
    for seed in past.FP:
        include(seen, past.generate(seed))
    check(len(seen) == 7152, "history")
    for k in SEEDS:
        include(seen, p.generate(k))
    check(len(seen) == 7296, "collision")
    return len(seen)


def signature(seed, forms):
    rows = p.generate(seed)
    return {
        "seed": seed,
        "revision": preflight.REVISION,
        "rows": lab_plan.digest(rows),
        "prompts": {f: lab_plan.digest(prompts(rows, f)) for f in forms},
    }
