"""Separate an answer read from a donor from a letter read under the receiver's query."""

from experiments.cale import full, lab_plan, legend_plan, preflight
from experiments.cale import match_plan as previous
from experiments.cale.causal_stats import check

ROOT, WIDTH = previous.ROOT, previous.WIDTH
COHORTS = {"208": (280340, 280342), "209": (280343, 280344)}
SEEDS = {
    s: f"recombine-{g}{a}"
    for g, pair in COHORTS.items()
    for s, a in zip(pair, "ab", strict=True)
}
INPUTS = {
    280340: "a4d9a145a23d7be2b7ecea2912c2e49e4060d66b4aa24bc8039ec46ca0bdc2fc",
    280342: "1cf41569842b98eb160572e8c0f638501d4226e074944efd04c06d41e4f0c341",
    280343: "e8f809d741f7cdbc83b476446b703530c31347f9b4cb05f93a6ee5c060e8be49",
    280344: "698b4ffd0c406a42bcf2a72172b7d29e1d6977c6f5b39c0616999d98a0cb56b7",
}
SIGNED = {
    280340: "52ba3b9ec232596e8b19b2fa3271457fb7c25bfc9d72409497ed4194a976b15d",
    280342: "a7eca9cdf0bdd8f582d0a7272550c0df4ce054949419e5a4687056abe9d3dc33",
    280343: "190b7f9f8b6af2c3ab4c58e0a43a66c2ac01f73a1e7e2778d4b0649d76100033",
    280344: "2fd932736f090ec523b6455fb51fad7c2ca97ce56852c0cb427bdfc5223e3b7d",
}
DONORS = {"cross": 7, "aligned": 3, "cue": 4}
SIDES = ("left", "right")
MODES = tuple(f"{donor}-{side}" for donor in DONORS for side in SIDES)
ARMS, KEYS, LAYOUTS = previous.ARMS, previous.KEYS, previous.LAYOUTS
RULES = {
    "revision": preflight.REVISION,
    "cohorts": {g: list(pair) for g, pair in COHORTS.items()},
    "prior": "Designed after 206, while 207 runs. Tests recombination, not a reanalysis or rescue of the 206/207 specificity and component gates. Earlier 8592 unordered lists excluded. No reuse of screening lists.",
    "question": "Does a transferred label follow the receiver question even when the new label is neither the original nor the donor answer? Does the same movement leave the other question intact?",
    "design": "Korean first vs last query, 96 lists per cohort. Four layouts per list, two endpoint orderings x two within-pair orders. Each of the two physical pairs contains an endpoint and a distractor. Other within-pair order XORs side, endpoint order and list parity. Each exact batch of eight crosses independent AB and CD flips with the two queries. No label ordering repeated in place of a failed cell.",
    "masks": {"left": 1, "right": 2, "query": 4},
    "donors": DONORS,
    "native": "Before interventions require both cohorts separately: at least 72/96 unique native winners in every one of 32 cells and 64/96 both-correct for every XOR 1..7 pairing. Require positive worst-competitor logit margin and signed win (unique correct +1, otherwise -1) in every 24-list panel x cell and every 100000-draw stratified paired lower bound per cell. Do not remove originally incorrect examples. Stop on failure.",
    "prediction": "On every receiver the four distinct letters are original, correct after swapping both label pairs, correct after reversing question only, correct after swapping both and reversing question (cross donor). Transplanting the queried pair's label states from cross or aligned predicts the second; transplanting the other pair, or cue-only donor, predicts the first. Natural reference is the intact receiver with just the transplanted pair's labels swapped (no label change for cue-only).",
    "intervention": "Layer 23 output: transfer both printed letters of a fixed physical pair from the donor. Use exact 206-207 edit, rotations, homologous, layer 24 block, keep, near, rescue and revert arms. Require exact restored states and full score replays. Retain live and fixed final MoE; lock and lock_fixed prefix sensitivity cannot rescue a failure. For each donor and layout, the homologous edit must exactly equal the opposing physical-pair edit. No future-token effects.",
    "exact": "Swapping the late letters alone cannot change hidden states before their first position. Likewise the early swap must leave pre-options unchanged. Matched controls use two signed permutations and <=1e-9 relative L2 error. Homologous swaps validated on scores for all four layouts. Use argmax only for a unique winner. In distance comparisons every margin is measured toward the same single-swap target vs its strongest alternative, including baseline distance. Block preference itself is measured toward original vs strongest alternative.",
    "modes": list(MODES),
    "keys": KEYS,
    "controls": previous.RULES["controls"],
    "hypotheses": "For cross, predict a third letter on queried-pair transfer. Require both cross and aligned, live and fixed, each cohort, each queried side. Use target versus strongest of three alternatives, and signed win. Require positive after edit, and increase over base, both rotations, opposite pair and cue-only same site. Require shorter distance to intact single-swap reference than every same comparison, in absolute margin error and mismatch of winning letter (tie fifth value). Report all four choices and ties.",
    "path": "Additionally require positive reference preference for keep and positive original preference for block. Block must recover baseline closer than edit, near and both block rotations. Keep must recover natural reference closer than baseline, block, both keep rotations and opposite edit and recover the actual edit closer than baseline, block and both keep rotations. Both distance metrics as above. No claim of unique path or weight storage.",
    "specificity": "For the other-pair edit from each changed donor and cue-only edit at either site, require positive original preference in both metrics under the same tests. Require >=90% retention on native correct receiver + intact single-swap reference + donor in every such cell for strong preservation. Do not use this subset for mean contrasts. No promotion of failed criteria.",
    "analysis": "Statistical units are lists, same paired draws and alpha as 206. Equal weight per cell, show all 32. For the two queried sides split 16 cells each (first/last balanced). Test pooled and each side. Require all four 24-list panel means positive and lower bound above zero (100000 stratified list redraws PCG64 291953, one-sided 0.025/1024 per declared contrast). No claim about all cells from pooled results. No selection by largest observed change.",
}


def unique():
    return len(previous.f.history((*previous.prior.SEEDS, *previous.SEEDS, *SEEDS)))


def generate(seed):
    check(seed in SEEDS, "unassigned seed")
    return layout_rows(seed)


def layout_rows(seed):
    """Shared crossed layout. Each study separately seals its seeds and IDs."""
    template = previous.generate(seed)
    rows = []
    for block in range(48):
        start = 32 * block
        nums = template[start]["list"]
        for layout in range(4):
            orientation, side = divmod(layout, 2)
            options = []
            for pair in range(2):
                endpoint = nums[-1 if pair ^ orientation else 0]
                distractor = nums[1 + (pair ^ ((block // 2) % 2))]
                part = [endpoint, distractor]
                if side ^ (pair & (orientation ^ (block % 2))):
                    part.reverse()
                options.extend(part)
            for mask in range(8):
                cue = mask >> 2
                labels = ("BA" if mask & 1 else "AB") + ("DC" if mask & 2 else "CD")
                slot = options.index(nums[-1 if cue else 0])
                rows.append(
                    {
                        "id": f"recombine-{seed}-{block}-{layout}-{mask}",
                        "block": block,
                        "layout": layout,
                        "mask": mask,
                        "cue": cue,
                        "question": template[start + cue * 8]["question"],
                        "list": nums,
                        "letters": labels,
                        "options": options.copy(),
                        "slot": slot,
                        "pair": slot // 2,
                        "prompt_gold": "ABCD".index(labels[slot]),
                    }
                )
    validate(rows)
    return rows


def validate(rows):
    check(len(rows) == len({r["id"] for r in rows}) == 1536, "row count")
    for i, r in enumerate(rows):
        block, cell = divmod(i, 32)
        layout, mask = divmod(cell, 8)
        nums = r["list"]
        cue = mask >> 2
        check(
            (block, layout, mask, cue)
            == (r["block"], r["layout"], r["mask"], r["cue"]),
            "row order",
        )
        check(
            len(set(nums)) == 4
            and sorted(nums) == sorted(r["options"])
            and sorted(r["letters"]) == list("ABCD"),
            "options",
        )
        check(
            ("맨 뒤에" if cue else "맨 앞에") in r["question"]
            and r["options"][r["slot"]] == nums[-1 if cue else 0],
            "question",
        )
        check(
            r["pair"] == r["slot"] // 2 == ((layout >> 1) ^ cue)
            and r["letters"][r["slot"]] == "ABCD"[r["prompt_gold"]],
            "answer",
        )
        check(
            {rows[i ^ k]["prompt_gold"] for k in (0, 3, 4, 7)} == set(range(4)),
            "answers not distinct",
        )
        for bit in (1, 2, 4):
            peer = rows[i ^ bit]
            check(
                peer["list"] == nums
                and peer["options"] == r["options"]
                and (r["question"] != peer["question"]) == (bit == 4),
                "changed unrelated fields",
            )
            changed = [j for j in range(4) if r["letters"][j] != peer["letters"][j]]
            check(changed == {1: [0, 1], 2: [2, 3], 4: []}[bit], "label change")


def positions(side):
    j = SIDES.index(side)
    pairs = [[-40, -33], [-26, -19]]
    return {"target": pairs[j], "other": pairs[1 - j]}


def predictions(rows):
    truth = [r["prompt_gold"] for r in rows]
    out = {
        "original": truth,
        "swapped": [truth[i ^ 3] for i in range(len(rows))],
        "reversed": [truth[i ^ 4] for i in range(len(rows))],
        "cross": [truth[i ^ 7] for i in range(len(rows))],
    }
    out["winner"] = {}
    for mode in MODES:
        donor, side = mode.split("-")
        bit = 0 if donor == "cue" else 1 << SIDES.index(side)
        out["winner"][mode] = [truth[i ^ bit] for i in range(len(rows))]
    return out


def batch_inputs(seed, tok):
    return encode_rows(generate(seed), tok)


def encode_rows(rows, tok):
    prompts = legend_plan.prompts(rows, "tag")
    ids = [
        tok.apply_chat_template(
            [{"role": "user", "content": s}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        )
        for s in prompts
    ]
    check(len({tuple(t[-WIDTH:]) for t in ids}) == 1, "chat tail")
    for i, t in enumerate(ids):
        check(t[-4:] == legend_plan.TAIL and len(t) == 94, "token layout")
        for j in range(4):
            k = -40 + 7 * j
            check(
                tok.decode([t[k]]).strip(" [") == rows[i]["letters"][j]
                and tok.decode(t[k + 3 : k + 5]) == rows[i]["options"][j],
                "wrong label/token",
            )
        for bit in (1, 2, 4):
            peer = ids[i ^ bit]
            delta = [
                j - len(t)
                for j, (a, b) in enumerate(zip(t, peer, strict=True))
                if a != b
            ]
            if bit == 4:
                check(
                    delta
                    and max(delta) < -40
                    and len(delta) == 1
                    and tok.decode(t).replace(
                        "맨 " + ("뒤" if i & 4 else "앞") + "에",
                        "맨 " + ("앞" if i & 4 else "뒤") + "에",
                        1,
                    )
                    == tok.decode(peer),
                    "cue",
                )
            else:
                check(delta == positions(SIDES[bit - 1])["target"], "mixed token edit")
    return (
        rows,
        ids,
        {
            "prompts": lab_plan.digest(prompts),
            "tokens": lab_plan.digest(ids),
            "lengths": sorted(set(map(len, ids))),
        },
    )


def contract(seed):
    rows = generate(seed)
    return {
        "seed": seed,
        "rules": RULES,
        "inputs": INPUTS[seed],
        "rows": lab_plan.digest(rows),
        "positions": {side: positions(side) for side in SIDES},
        "predictions": lab_plan.digest(predictions(rows)),
    }


def verify(folder):
    obj = preflight.read(folder / "rules.json")
    seed = obj["seed"]
    check(
        folder.name == SEEDS[seed]
        and obj == contract(seed)
        and lab_plan.digest(obj) == SIGNED[seed]
        and lab_plan.digest(preflight.read(folder / "predictions.json"))
        == obj["predictions"],
        "changed contract",
    )
    return seed


if __name__ == "__main__":
    check(unique() == 8784, "list overlap")
    for seed, name in SEEDS.items():
        folder = ROOT / name
        obj = contract(seed)
        check(lab_plan.digest(obj) == SIGNED[seed], "unsigned contract")
        folder.mkdir(exist_ok=False)
        full.dump(folder / "rules.json", obj)
        full.dump(folder / "predictions.json", predictions(generate(seed)))
        verify(folder)
