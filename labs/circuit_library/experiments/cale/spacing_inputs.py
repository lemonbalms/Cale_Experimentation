"""Controlled spelling of the first two options. The 210a pilot cannot confirm a prediction."""

import itertools

from experiments.cale import boundary_probe as b
from experiments.cale import lab_plan, legend_plan, preflight
from experiments.cale.causal_stats import check

ORDERS = [
    "".join(order) for order in itertools.permutations("ABCD") if order[0] < order[1]
]
PILOT = {
    "revision": preflight.REVISION,
    "seed": b.SEED,
    "lists": 12,
    "masks": [-1, 0, 1, 2, 3, 4],
    "purpose": "Reuse only the first 12 lists in 210a. Assess whether arbitrary label orders and alternate token boundaries admit the original task. No activation edits. Measure all six layouts on identical questions, numbers, letters and slot choices.",
    "rule": "Keep arbitrary label pairs for the planned confirmation if every form reaches 85% correct unique choices overall and at least 75% for each of six unordered pairs. Otherwise separate eligible and ineligible layouts and design the new study before collecting any new lists.",
}


def frame(source, index, block, cue, slot, labels, swap, mask, uid):
    row = source[32 * index + 16 * cue + 4 * cue]
    numbers = row["list"]
    options = row["options"].copy()
    check(
        row["cue"] == cue
        and row["slot"] == 0
        and options[0] == numbers[-1 if cue else 0],
        "layout",
    )
    if slot:
        options[0], options[1] = options[1], options[0]
    letters = labels[1] + labels[0] + labels[2:] if swap else labels
    return {
        "id": uid,
        "block": block,
        "mask": mask,
        "cue": cue,
        "slot": slot,
        "order": labels,
        "swap": swap,
        "list": numbers.copy(),
        "question": row["question"],
        "options": options,
        "letters": letters,
        "prompt_gold": "ABCD".index(letters[slot]),
    }


def pilot():
    source = b.p.generate(PILOT["seed"])
    out = []
    for i in range(PILOT["lists"]):
        for mask in PILOT["masks"]:
            for j, labels in enumerate(ORDERS):
                for slot, swap in itertools.product(range(2), repeat=2):
                    out.append(
                        frame(
                            source,
                            i,
                            i,
                            i % 2,
                            slot,
                            labels,
                            swap,
                            mask,
                            f"pilot-{i}-{mask}-{j}-{slot}-{swap}",
                        )
                    )
    return out


def encode(rows, tok):
    table = b.forms(tok)
    prompts = []
    ids = []
    cache = {}
    for r in rows:
        s = legend_plan.render(r, "tag")
        check(s.count("\n[") == 1 and r["mask"] in [-1, *range(16)], "frame")
        if r["mask"] >= 0:
            s = s.replace("\n[", "\n [")
        if s not in cache:
            cache[s] = tok.apply_chat_template(
                [{"role": "user", "content": s}],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="off",
                return_dict=False,
            )
        orig = cache[s]
        seq = (
            orig.copy()
            if r["mask"] < 0
            else b.change(orig, r["letters"], table, r["mask"])
        )
        check(
            len(seq) == (94 if r["mask"] < 0 else 95)
            and seq[-4:] == legend_plan.TAIL
            and tok.decode(seq) == tok.decode(orig)
            and s in tok.decode(seq),
            "tokenization drift",
        )
        for k, where in enumerate(b.LABELS):
            check(
                tok.decode([seq[where]]).strip(" [") == r["letters"][k]
                and tok.decode(seq[where + 1 : where + 3]) == "] "
                and tok.decode(seq[where + 3 : where + 5]) == r["options"][k],
                "wrong site",
            )
        ids.append(seq)
        prompts.append(s)
    check(
        len(ids) % 8 == 0 and len({tuple(t[-13:]) for t in ids}) == 1,
        "incomplete batch",
    )
    for i, t in enumerate(ids):
        check(
            [
                k - len(t)
                for k, (x, y) in enumerate(zip(t, ids[i ^ 1], strict=True))
                if x != y
            ]
            == [-40, -33],
            "unpaired",
        )
        check(
            rows[i]["prompt_gold"] != rows[i ^ 1]["prompt_gold"]
            and rows[i]["options"] == rows[i ^ 1]["options"]
            and rows[i]["question"] == rows[i ^ 1]["question"],
            "wrong pairing",
        )
    return ids, {
        "prompts": lab_plan.digest(prompts),
        "tokens": lab_plan.digest(ids),
        "lengths": sorted(set(map(len, ids))),
    }
