"""Seal the crossed comparison of numeric slot, label, order and token boundary."""

import itertools
from collections import Counter
from pathlib import Path

from experiments.cale import full, lab_plan, preflight
from experiments.cale import spacing_inputs as inp
from experiments.cale import span_plan as old
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
COHORTS = {"212": (280363, 280364), "213": (280365, 280367)}
SEEDS = {
    s: f"spacing-{g}{a}"
    for g, pair in COHORTS.items()
    for s, a in zip(pair, "ab", strict=True)
}
INPUTS = {
    280363: "641f9b91ebfb36a7309ebf8ed36590b698de6ba95aeeba83c2ef1059122fade3",
    280364: "2453654cece150efc12b945a3ef05dc90316dd1f8f7f7c5da65a3b122ff5ac1c",
    280365: "706c713972d5bae753dcb1537542408c70c883c9d90e5dbc31baff2b8c606f1c",
    280367: "41c506bd8478f433db423254152a78186048540e3797472c87cb85c96fe1b19b",
}
SIGNED = {
    280363: "d933b852025eb83caaf9e9445b334243b19d78a4ae5ee4f2a705c839d8996d00",
    280364: "7a78a7106a93b4bfca9f6361a816f95b5fa5224a94e6d5f6c262acd0ee33a4ce",
    280365: "356fb3171b646a297f33e98c71deffec45f3f465506ae817dae713ffaf569482",
    280367: "d2963a31d9b020c477e0921766820e8923cdc5a77b3e985a681f46a6004aa019",
}
FORMS = (-1, 0, 1, 2, 3, 4)
LABELS = (("AB", "CD"), ("AC", "BD"), ("AD", "BC"))
L, B, S, J, D, R = old.L, old.B, old.S, old.J, old.D, old.R
# Compare same number of later brackets, spaces and the tens of both numbers.
SITES = {
    "l": L,
    "b": B,
    "s": S,
    "j": J,
    "r": R,
    "c": [k + 14 for k in B],
    "d": D[::2],
    "u": [B[0]],
    "v": [B[1]],
}
INITIAL = ("l", "b", "s", "lb", "ls", "lj", "lr", "r", "lc", "ld", "lu", "lv", "full")
CUTS = ("b", "s")
ARMS = (*INITIAL, *(cut + "." + k for cut in CUTS for k in old.PATHS))
KEYS = ["base"] + [k + end for k in ARMS for end in ("", ".fixed")]
RULES = {
    "revision": preflight.REVISION,
    "cohorts": {g: list(pair) for g, pair in COHORTS.items()},
    "prior": "After studying 210 and 211 including both orderings and a 12-list tokenizer pilot on 210a. Use first four eligible seeds after 280361, skipping only overlaps (280362 and 280366). Exclude 8976 previous lists. Keep both 96-list cohorts separate.",
    "design": "Each list has one question and two slots for the target. Only the front two numbers switch slots. Two complementary label families, both orders, yield each correct letter once at each slot. All 24 permutations at each slot twice per cue in every 24-list stratum. Same-list effects only. The question and role of distractors vary across lists.",
    "forms": {
        "-1": "94 original",
        "0": "95 add one leading space, standard tokens",
        "1": "95 first label fused",
        "2": "95 second label fused",
        "3": "95 both fused",
        "4": "95 third label fused, negative control",
    },
    "sites": SITES,
    "arms": list(ARMS),
    "native": "Before any intervention require each cohort separately, all 48 cells with >=72/96 unique choices, >=64/96 simultaneously correct in each XOR 1..7 pairing within form, positive four panel means and 100000 draw adjusted lower bounds in both signed win and correct versus strongest competitor margin. No filtering. Preserve paired changes including 94 vs 95 and 95 alternate vs default.",
    "primary": "Original 94, first slot, ascending front two labels. Independent extension to the same decoded 95 texts pooling masks 0,1,2,3,4 with equal weights. For X=B (closing brackets) or S (spaces), LX must prefer new, exceed L, X, LC (later brackets), LD (two tens), both displacements rotated at X and the other component LY. Require positive (LX-L)-(X-base) on new minus original. Test both metrics elsewhere. Report first and second bracket alone with L separately.",
    "path": "After layer 23 contrast LJ (L plus B and S) vs L. At output 24 block or retain only X in this identical comparison. Require LJ and keep to favor new, L and block to favor original. Keep must be closer to LJ than L, block, opposite keep, both keep rotations. Block closer to L than LJ, keep, opposite block, adjacent reset at L and both block rotations. Distances are absolute new-versus-strongest margin difference and winner disagreement with ties fifth. Require the same component site gate. Exact four-score replay of LJ and L on rescue and revert, exact natural peer when all live positions moved. No claim about a unique path.",
    "order": "Does L-only favor a descending-to-ascending switch over ascending-to-descending? Compare separately by slot at 94 and pooled 95. Holding the target letter and pair fixed requires changing order when the target moves, so use the full factorial. An order effect is not an intrinsic effect of any particular letter.",
    "slot": "For each of 94 and pooled 95, predict (LJ-LR) first exceeds second for both front orders averaged, also test ascending and descending separately. Test stronger LJ than LR at slot one, stronger LR than LJ at slot two, averaging both orders within a list. Contrast results and separate inequalities must not be conflated.",
    "boundary": "95 only. Matching the same decoded text and order, define E=LB-LS. Test both directions for changes in E from fusing just the queried label versus standard, fusing its neighbor, or fusing the third label. Require superiority to all three in both metrics, separately for each slot, averaging both label orders. Also test if intact target preference drops from fusing second vs standard and third, separately by slot. Report 94-95 as bundled input changes, never as isolated token effects.",
    "stats": "A list contributes one paired mean per test. For both cohorts independently require four positive 24-list means and positive lower bound at 0.025/2048 using the fixed 100000 stratified PCG64 draws. Require both recalculated and fixed last-expert variants with the original receiver background. Joint cap 2048 including native tests. Score target versus strongest and signed unique win (+1 else -1), including all misses and ties. No model fitting or reranking. Distinguish descriptive counts and registered claims.",
}


def unique():
    q = old.prior.previous
    return len(
        q.f.history((*q.prior.SEEDS, *q.SEEDS, *old.prior.SEEDS, *old.SEEDS, *SEEDS))
    )


def generate(seed):
    check(seed in SEEDS, "unregistered seed")
    return crossed(seed)


def crossed(seed):
    source = old.prior.layout_rows(seed)
    rows = []
    for block in range(48):
        left, right = LABELS[block % 3]
        flip = (block // 3) % 2
        cue = (block // 6) % 2
        for m, code in enumerate(FORMS):
            for side, slot, swap in itertools.product(range(2), repeat=3):
                front, back = (right, left) if side else (left, right)
                labels = front + (back[::-1] if flip else back)
                uid = f"spacing-{seed}-{block}-{m}-{side}-{slot}-{swap}"
                rows.append(
                    inp.frame(source, block, block, cue, slot, labels, swap, code, uid)
                    | {"side": side}
                )
    validate(rows)
    return rows


def validate(rows):
    check(len(rows) == len({r["id"] for r in rows}) == 2304, "incomplete rows")
    for i, r in enumerate(rows):
        block, cell = divmod(i, 48)
        m, which = divmod(cell, 8)
        check(
            (r["block"], r["mask"], r["side"], r["slot"], r["swap"])
            == (block, FORMS[m], which // 4, (which // 2) % 2, i % 2),
            "wrong ordering",
        )
        origin = rows[block * 48 + which]
        check(
            all(
                r[k] == origin[k]
                for k in (
                    "question",
                    "list",
                    "options",
                    "letters",
                    "prompt_gold",
                    "cue",
                )
            ),
            "changed task",
        )
        check(
            r["options"][r["slot"]] == r["list"][-1 if r["cue"] else 0]
            and sorted(r["list"]) == sorted(r["options"])
            and ("맨 뒤에" if r["cue"] else "맨 앞에") in r["question"],
            "prompt",
        )
        check(
            "ABCD"[r["prompt_gold"]] == r["letters"][r["slot"]]
            and r["letters"][:2] == rows[i ^ 1]["letters"][:2][::-1]
            and r["prompt_gold"] == rows[i ^ 3]["prompt_gold"]
            and r["options"] == rows[i ^ 1]["options"]
            and r["options"][:2] == rows[i ^ 2]["options"][:2][::-1]
            and r["options"][2:] == rows[i ^ 2]["options"][2:],
            "cross",
        )
    for i in range(0, len(rows), 8):
        part = rows[i : i + 8]
        check(
            Counter(r["prompt_gold"] for r in part)
            == Counter({k: 2 for k in range(4)}),
            "label balance",
        )
    for start in (0, 24 * 48):
        for slot in range(2):
            cells = Counter(
                (r["letters"], r["cue"])
                for r in rows[start : start + 24 * 48]
                if r["slot"] == slot and r["mask"] == 0
            )
            check(len(cells) == 48 and set(cells.values()) == {2}, "order balance")


def predictions(rows):
    y = [r["prompt_gold"] for r in rows]
    return {
        "base": y,
        "swap": [y[i ^ 1] for i in range(len(y))],
        "same_letter_other_slot": [i ^ 3 for i in range(len(y))],
    }


def batch_inputs(seed, tok):
    rows = generate(seed)
    ids, info = inp.encode(rows, tok)
    for i, t in enumerate(ids):
        start = i // 48 * 48 + i % 8
        ref = ids[start + 8]
        raw = ids[start]
        check(
            raw[-40:] == ids[start + 16][-40:]
            and tok.decode(ref).replace("\n [", "\n[", 1) == tok.decode(raw),
            "leading space",
        )
        if i >= start + 8:
            check(
                tok.decode(t) == tok.decode(ref) and len(t) == len(ref), "unequal text"
            )
    return rows, ids, info


def contract(seed):
    rows = generate(seed)
    return {
        "seed": seed,
        "rules": RULES,
        "inputs": INPUTS[seed],
        "rows": lab_plan.digest(rows),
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
        "contract drift",
    )
    return seed


if __name__ == "__main__":
    check(unique() == 9168, "overlap")
    for seed, name in SEEDS.items():
        obj = contract(seed)
        check(lab_plan.digest(obj) == SIGNED[seed], "unsigned plan")
        folder = ROOT / name
        folder.mkdir(exist_ok=False)
        full.dump(folder / "rules.json", obj)
        full.dump(folder / "predictions.json", predictions(generate(seed)))
