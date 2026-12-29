"""Factor the first/last choice into rank, value, physical slot and printed label."""

from collections import Counter
from pathlib import Path

from experiments.cale import causal_glyph as g
from experiments.cale import preflight
from experiments.cale.causal_stats import check

SEEDS = {280206: "binding-139", 280207: "rebinding-140"}
LETTERS = "ABCD"
# row xor mask, from a particle pair up to the list reversal.
MASKS = {
    "label": 2,
    "slot": 6,
    "value": 12,
    "rank": 9,
    "standard": 4,
    "source": 8,
    "particle": 1,
}
BATCH = 8


def flip(xs, i, j):
    out = list(xs)
    out[i], out[j] = out[j], out[i]
    return out


def generate(seed):
    result = []
    for u in g.prompts.make(seed, (0,)):
        if u["suffix"]:
            continue
        nums, opts = u["list"], u["options"]
        left, right = opts.index(nums[0]), opts.index(nums[3])
        for mask in range(16):
            seq = flip(nums, 0, 3) if mask & 8 else nums
            display = flip(opts, left, right) if mask & 4 else opts
            labels = "".join(flip(LETTERS, left, right)) if mask & 2 else LETTERS
            suffix = mask & 1
            q = u["question"].replace(
                "오른쪽에서", "오른쪽" + g.prompts.PARTICLES[suffix]
            )
            q = q.rsplit("[", 1)[0] + "[" + ", ".join(seq) + "]"
            check(q == u["question"] or mask & 9, "unplanned edit")
            slot = display.index(seq[-1])
            first = display.index(seq[0])
            result.append(
                u
                | {
                    "id": f"bind-{seed}-{u['block']}-{u['ending']}-{mask}",
                    "question": q,
                    "list": seq,
                    "options": display,
                    "letters": labels,
                    "letter": labels[slot],
                    "gold": LETTERS.index(labels[slot]),
                    "slot": slot,
                    "matched": seq[-1],
                    "mirror": LETTERS.index(labels[first]),
                    "suffix": suffix,
                    "mask": mask,
                    "candidate": [v in (seq[0], seq[3]) for v in display],
                }
            )
    validate(result)
    return result


def axes(r):
    rank = r["suffix"]
    value = r["list"][-1 if rank else 0]
    slot = r["options"].index(value)
    return {
        "rank": rank,
        "value": value,
        "slot": slot,
        "label": LETTERS.index(r["letters"][slot]),
    }


def validate(rows):
    check(len(rows) == len({r["id"] for r in rows}) == 1536, "coverage")
    for i, r in enumerate(rows):
        check(
            (r["block"], r["panel"], r["ending"], r["mask"])
            == (i // 32, i // 768, i // 16 % 2, i % 16),
            "index",
        )
        check(
            r["list"][-1] == r["options"][r["slot"]] == r["matched"]
            and r["letter"] == r["letters"][r["slot"]] == LETTERS[r["gold"]],
            "answer",
        )
        a = axes(r)
        check(a["label"] == r["gold" if r["suffix"] else "mirror"], "endpoint")
        for key in ("label", "slot", "value", "rank"):
            b = axes(rows[i ^ MASKS[key]])
            check([k for k in a if a[k] != b[k]] == [key], "impure donor")
    for panel in range(2):
        for mask in range(16):
            c = Counter(
                (r["mirror"], r["gold"])
                for r in rows
                if r["panel"] == panel and r["mask"] == mask
            )
            check(len(c) == 12 and set(c.values()) == {4}, "panel balance")


def history():
    from experiments.cale import finalwrite_audit as past

    seen = past.history()
    for t in past.CURRENT:
        past.previous.region_audit.include(seen, t.rows())
    check(len(seen) == 5088, "history")
    for seed in SEEDS:
        past.previous.region_audit.include(seen, generate(seed))
    check(len(seen) == 5184, "overlap")
    return seen


def fingerprint(packed):
    tok = preflight.check_tokenizer(Path(packed))
    for seed in SEEDS:
        data = generate(seed)
        print(seed, g.prompts.fingerprint(data, tok))


FINGERPRINTS = {
    280206: (
        "52b810d4dfed9aa29f4ae92d4b18858317c078e0b2b5f05f2a0fece598ed7b68",
        "3501e36d04237102391d6e099f00053d848ccda1fa4cb9138e43a85d3791917d",
    ),
    280207: (
        "f03643f668b81337377fa79646fec945645bc906bd0302762f6d17e1e28d104a",
        "27eed0c068e950ad21b8fcc427a9d5d935c36e488da56363c4c02c31e3ecd325",
    ),
}
SITES = "a0706ade373ac524b72f38e6e6fc62390d3ba968b06162012b3bdd8d30422802"
PARTS = ("full", "code", "rest", "other")
RULES = {
    "model": preflight.REVISION,
    "head": g.HEAD,
    "seeds": list(SEEDS),
    "batch": 8,
    "design": "Two fresh groups of 48 lists in panels of 24. Two endings. Toggle list endpoints (8), endpoint numbers between physical option slots (4), the two endpoint labels (2), and 에서 to 부터 (1). Each prompt asks for last. Expected behavior variable targets FIRST with 에서, LAST with 부터. It is not truth. Physical order left to right. No filtering.",
    "native": "Per ending x layout x particle require >=75% predicted behavior and positive list-bootstrap lower bounds on tracked minus rival logit and unique winner contrasts with positive means in each panel. Per ending and fixed remaining bits require >=2/3 both tracked in each paired relabeling (2), moving labeled pair (6), changing displayed numbers (4), and particle pair (1). Report truth, ties and top gaps. If nonstandard labels fail, suspend interpretation of label vs slot, keep descriptive results. Recheck standard only with comparisons 4 and 1 and 12 (number only), and 9 (rank only); use 8 as further flip. Require both cohorts.",
    "lens": "At all 0..39 read post-attention and post-MLP states of last input through unchanged detached final mixer and four original rows. At 39 require exact native reference logits. Report earliest native gate, earliest with persistence to end. Descriptive only, no evidence of use.",
    "site": "Take the final L39 pre-MLP last-token input X=R+A, R the carried L38 state and A the original realized attention write. Keep A fixed, inject donor R or its A-D projection or perpendicular part or E-H projection via the signed donor-minus-self change. Source for each row is its XOR partner, including both directions. Original BF16 head and actual MLP, mixture and logits. Native replay, recomposition and return to starting state exact. Keep same examples and batch anchors.",
    "donors": MASKS,
    "parts": list(PARTS),
    "prediction": "For label, standard, source and particle expect a flip; rank, value and slot expect preservation. Compare each of the four edits against two separately seeded within-magnitude signed permutations at X (relative error <=1e-9) and code vs same rank E-H. Only the first four masks isolate one predicted variable. Context swaps involve real input changes and do not assume perfectly matched other features.",
    "tests": "Score=tracked minus rival, choice=tracked +1 rival -1 else 0 including ties. For each donor take origin minus edit and require raw effect and effect minus absolute paired control effect positive. For code vs other and code vs rest require positive difference minus absolute paired control difference. Also report reverse preference. All cells separately, both panels positive and stratified bootstrap 100000 draws 24+24 PCG64 seed 291953, tail .025/512 for both metrics, studies, sites of native reads, all donors and contrasts (lens except final descriptive). Conjunction over cells. Exact effects conditional on actual change size.",
    "decision": "Claim local transfer on a flip only for native-eligible inputs in both cohorts and both metrics passing for full and component; code also must exceed E-H. For selectivity require track retained in >=90% of originally tracked cases in EACH preservation cell. Require >=1 same list per panel in each cohort meeting all relevant cells for strong within-list claim (native, real and two rotations, preserve and flip, both endings, both directions). No semantic claim in failed regime. No general claim beyond these sentences. Distinguish expected behavior from actual truth.",
    "control_seeds": [371011, 371012],
}


def contract(seed):
    from experiments.cale import lab_plan

    data = generate(seed)
    txt, tokens = FINGERPRINTS[seed]
    check(lab_plan.digest([g.prompts.render(r) for r in data]) == txt, "prompts")
    return RULES | {
        "seed": seed,
        "prompts": txt,
        "input_ids": tokens,
        "sites": SITES,
        "rows": lab_plan.digest(data),
    }
