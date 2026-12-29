"""Cross the order of the two distractors with both positions of the candidate pair."""

from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale import tandem_plan as prior
from experiments.cale.causal_stats import check

ROOT = Path(__file__).parent
DISCOVERY = 280303
COHORTS = {"202": (280306, 280307), "203": (280308, 280312)}
SEEDS = {
    seed: f"flank-{name}{letter}"
    for name, pair in COHORTS.items()
    for letter, seed in zip("ab", pair, strict=True)
}
FORMS = ("number", "choose")
PAIRS = {
    "candidate_tags": 1,
    "candidate_digits": 2,
    "other_tags": 4,
    "same": 3,
    "cross": 7,
    "particle": 8,
}
MASKS = {"same": 3, "cross": 7}
RULES = {
    "screen": DISCOVERY,
    "forms": list(FORMS),
    "revision": preflight.REVISION,
    "purpose": "Select only the question ending on 48 screening lists excluded from confirmation. Both forms identical to the prior tagged form, using one ending throughout.",
    "cells": "48 lists x 2 candidate locations (0 first two entries, 1 last two entries) x bit mask 1 tag order, 2 digit order, 4 distractor letter order, 8 particle. Batches of eight hold location, list and particle fixed. Target is first number for 에서, last for 부터. Always score actual last number separately.",
    "paired": PAIRS,
    "selection": "Maximize minimum of worst native cell hits minus 36 and worst pair hits minus 32, then total hits, then declared order. Require 36,32 and positive 24-list stratum means for both score and unique choice on screening. If neither passes, keep all failures, do not claim validation.",
    "native": "Confirmation: require at least 72/96 tracked and 64/96 paired on every one of the specified pairings, positive four 24-list panel means and paired lower bounds for both metrics in all 32 cells in both studies. No overrides.",
    "confirm": {k: list(v) for k, v in COHORTS.items()},
    "statistics": prior.RULES["statistics"],
}


def generate(seed, form):
    raw = prior.m.p.generate(seed)
    out = []
    for block in range(48):
        u = raw[block * 32 + 16 * FORMS.index(form)]
        numbers = u["list"]
        for region in range(2):
            for mask in range(16):
                suffix = mask >> 3
                q = raw[block * 32 + 16 * FORMS.index(form) + suffix]["question"]
                candidate = [numbers[0], numbers[-1]]
                other = numbers[1:3].copy()
                if block % 2:
                    other.reverse()
                if mask & 2:
                    candidate.reverse()
                opts = other + candidate if region else candidate + other
                text = list("ABCD")
                for bit, start in ((1, region * 2), (4, 2 - region * 2)):
                    if mask & bit:
                        text[start], text[start + 1] = text[start + 1], text[start]
                labels = "".join(text)
                slot = opts.index(numbers[-1])
                label = labels[slot]
                flags = [v in candidate for v in opts]
                out.append(
                    {
                        "id": f"flank-{seed}-{form}-{block}-{region}-{mask}",
                        "block": block,
                        "region": region,
                        "mask": mask,
                        "suffix": suffix,
                        "question": q,
                        "letters": labels,
                        "options": opts,
                        "list": numbers,
                        "candidate": flags,
                        "letter": label,
                        "gold": "ABCD".index(label),
                        "mirror": "ABCD".index(labels[opts.index(numbers[0])]),
                        "slot": slot,
                    }
                )
    verify_rows(out)
    return out


def verify_rows(rows):
    check(len(rows) == len({r["id"] for r in rows}) == 1536, "row count")
    for j, r in enumerate(rows):
        b, g, m = j // 32, (j // 16) % 2, j % 16
        check(
            (b, g, m) == (r["block"], r["region"], r["mask"]) and r["suffix"] == m >> 3,
            "row order",
        )
        check(
            sorted(r["options"]) == sorted(r["list"])
            and sorted(r["letters"]) == list("ABCD")
            and (r["letters"] == "ABCD") == (m & 5 == 0),
            "invalid options",
        )
        for i, k in ((0, "mirror"), (-1, "gold")):
            check(
                r["letters"][r["options"].index(r["list"][i])] == "ABCD"[r[k]], "truth"
            )
        a = r["candidate"]
        check(a == [int(i // 2) == g for i in range(4)], "candidate positions")
        for bit in PAIRS.values():
            peer = rows[j ^ bit]
            check((r["question"] != peer["question"]) == (bit == 8), "question")
            check((r["gold"] != peer["gold"]) == (bit in (1, 2)), "mapping")
            for i, flag in enumerate(a):
                check(
                    (r["letters"][i] != peer["letters"][i])
                    == bool(bit & (1 if flag else 4))
                    and (r["options"][i] != peer["options"][i])
                    == bool(flag and bit & 2),
                    "unclean pair",
                )


def targets(rows):
    return {
        "target": [r["gold" if r["suffix"] else "mirror"] for r in rows],
        "rival": [r["mirror" if r["suffix"] else "gold"] for r in rows],
        "gold": [r["gold"] for r in rows],
    }


def encoded(rows, tok, cue="particle"):
    text = prior.m.prompts(rows, "tag")
    ids = [
        tok.apply_chat_template(
            [{"role": "user", "content": s}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        )
        for s in text
    ]
    check(len({tuple(t[-13:]) for t in ids}) == 1, "suffix")
    for i, (r, t) in enumerate(zip(rows, ids, strict=True)):
        check(t[-4:] == prior.m.TAIL, "chat ending")
        layout = prior.sites(r)
        for j in range(4):
            q = -40 + j * 7
            check(
                tok.decode([t[q]]).strip(" [") == r["letters"][j]
                and tok.decode(t[q + 3 : q + 5]) == r["options"][j],
                "wrong label/token",
            )
        for bit in (1, 2, 4, 8):
            mate = ids[i ^ bit]
            changes = [
                j - len(t)
                for j, (a, b) in enumerate(zip(t, mate, strict=True))
                if a != b
            ]
            if bit == 8 and cue != "particle":
                a, b = ("뒤", "앞") if cue == "edge" else (r["list"][-1], r["list"][0])
                if not r["suffix"]:
                    a, b = b, a
                check(
                    changes and max(changes) < -40 and len(changes) <= len(a),
                    "cue extent",
                )
                check(
                    tok.decode(t).replace("맨 " + a + "에", "맨 " + b + "에", 1)
                    == tok.decode(mate)
                    if cue == "edge"
                    else tok.decode(t).replace(
                        "숫자 " + a + "에", "숫자 " + b + "에", 1
                    )
                    == tok.decode(mate),
                    "cue text",
                )
            elif bit == 8:
                check(
                    len(changes) == 1
                    and changes[0] < -40
                    and tok.decode([t[changes[0]]])
                    == ("부터" if r["suffix"] else "에서"),
                    "particle",
                )
            else:
                want = {1: layout["tag"], 2: layout["digits"], 4: layout["other"][::3]}[
                    bit
                ]
                if bit == 2:
                    want = [
                        k
                        for z, k in enumerate(want)
                        if r["list"][0][z % 2] != r["list"][-1][z % 2]
                    ]
                check(changes == want and changes, "mixed token edit")
    return ids, {
        "prompts": lab_plan.digest(text),
        "tokens": lab_plan.digest(ids),
        "lengths": sorted(set(map(len, ids))),
    }


def history(extra=()):
    from experiments.cale import l38_plan as past
    from experiments.cale.region_audit import include

    seen = past.prior.history()
    for seed in past.FP:
        include(seen, past.generate(seed))
    for seed in (
        *prior.m.SEEDS,
        *prior.prev.prior.old.SEEDS,
        *prior.prev.prior.SEEDS,
        *prior.prev.SEEDS,
        *prior.SEEDS,
        DISCOVERY,
        *SEEDS,
        *extra,
    ):
        include(seen, prior.m.p.generate(seed))
    check(len(seen) == 8208 + 48 * len(extra), "history")
    return seen


if __name__ == "__main__":
    import sys

    tok = preflight.check_tokenizer(Path(sys.argv[1]))
    for seed in [DISCOVERY, *SEEDS]:
        for form in FORMS:
            _, info = encoded(generate(seed, form), tok)
            print(seed, form, lab_plan.digest(info), info["lengths"], flush=True)
