"""Paired bilingual queries that independently vary word order and relevant digit."""

import random

from experiments.cale import causal_bridge as bridge
from experiments.cale import causal_layout as layout
from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

NAME = "order-4"
SEED = 280038
N = 48
LANGS = ("en", "ko")
ORDERS = ("after", "before")
SHARDS = ("0", "1", "2")
ARMS = (
    "base",
    "question",
    "list",
    "rest",
    "ignored",
    "ignored_list",
    "ignored_rest",
    "digit",
    "hold",
    "send",
)
RULES = {
    "revision": preflight.REVISION,
    "seed": SEED,
    "n": N,
    "arms": list(ARMS),
    "design": "48 fresh lists, two sets of 24 with different templates. Every list in both languages and both clause orders. Each quartet independently varies the requested position (1,2) and record number (1,2).",
    "source": "Cut after 19. Question spans after changed index until first option value. List is intersection of that span with all list digits and their interior separators. Rest excludes this list span. Ignored arms swap the identical sites between record numbers. Digit swaps only the requested digit.",
    "path": "Hold or replay attention outputs starting at the first option value through readout at layers 20..27. Require exact equality at every cut of blocked suffix with base and replay suffix with swapped suffix.",
    "primary": "For each language: is adjusted question effect larger with list after index? Does excluding list tokens reduce it? Each effect subtracts absolute record-number effect at identical sites. Require both panel means positive and pooled lower 95% bootstrap bound >0 for both contrasts in both languages. Treat null effects with weak original separation as inconclusive.",
    "replication": "For list-after prompts, test raw question, question minus hold and send minus base in both languages, subtracting absolute record-number question perturbation in each case. Require positive means in both panels and both directions, and lower 95% bound >0. List alone and digit alone are descriptive.",
    "bootstrap": "10000 paired list resamples, stratified by panel; directions and both record labels averaged within lists.",
}


def draws(seed):
    """Generate raw lists even for seeds that cannot become valid trials."""
    rng = random.Random(seed)
    for i in range(N):
        v = [10 * x + rng.randrange(10) for x in rng.sample(range(1, 10), 4)]
        panel = i // 24
        a = i % 4
        b = (a + 1 + (i // 4) % 3) % 4
        options = [""] * 4
        for slot, x in zip(
            [a, b, *rng.sample(sorted(set(range(4)) - {a, b}), 2)],
            reversed(v),
            strict=True,
        ):
            options[slot] = str(x)
        yield i, panel, v, a, b, options


def items(seed=SEED):
    old = {
        tuple(sorted(r["options"]))
        for r in layout.t.prompts() + layout.items() + bridge.items()
    }
    rows = []
    for i, panel, v, a, b, options in draws(seed):
        check(tuple(sorted(options)) not in old, "list reuse")
        old.add(tuple(sorted(options)))
        for lang in LANGS:
            for order in ORDERS:
                for u in (1, 2):
                    for k in (1, 2):
                        if lang == "en":
                            ref = f"Record ID {u}."
                            query = (
                                f"Select item {k} counting from the right, with the last as 1."
                                if not panel
                                else f"Find number {k} from the end, counting the final entry as 1."
                            )
                            line = f"List: {v}"
                        else:
                            ref = f"문서 번호 {u}."
                            query = (
                                f"오른쪽에서 {k}번째 수를 고르세요. 맨 끝을 1번째로 셉니다."
                                if not panel
                                else f"끝에서 {k}번째 숫자를 찾으세요. 마지막 수가 첫째입니다."
                            )
                            line = f"목록: {v}"
                        q = "\n".join(
                            [
                                ref,
                                *([query, line] if order == "after" else [line, query]),
                            ]
                        )
                        rows.append(
                            {
                                "id": f"ord-{i:02}-{lang}-{order}-{u}-{k}",
                                "block": i,
                                "panel": panel,
                                "lang": lang,
                                "order": order,
                                "k": k,
                                "u": u,
                                "list": v,
                                "options": options,
                                "question": q,
                                "gold": (a, b)[k - 1],
                            }
                        )
    return rows


def contract():
    return RULES | {"rows": lab_plan.digest(items())}


def locate(rows, encode):
    """Derive site boundaries by changing fields separately without looking at labels."""

    def alternate(x):
        return 10 * (x // 10 % 9 + 1) + (x + 1) % 10

    def text(r):
        return {key: r[key] for key in ("id", "question", "options")}

    def diff(a, b):
        check(len(a) == len(b), "unequal lengths")
        return [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]

    groups = {}
    for j in range(0, len(rows), 4):
        quartet = rows[j : j + 4]
        check(
            [(r["u"], r["k"]) for r in quartet] == [(1, 1), (1, 2), (2, 1), (2, 2)],
            "wrong quartet order",
        )
        r = quartet[0]
        tokens = [encode(text(row)) for row in quartet]
        index = diff(tokens[0], tokens[1])
        label = diff(tokens[0], tokens[2])
        check(
            len(index) == len(label) == 1
            and label[0] < index[0]
            and index == diff(tokens[2], tokens[3])
            and label == diff(tokens[1], tokens[3]),
            "wrong contrast",
        )
        changed = text(r)
        changed["question"] = r["question"].replace(
            str(r["list"]), str([alternate(x) for x in r["list"]])
        )
        span = diff(tokens[0], encode(changed))
        other = text(r)
        other["options"] = [str(alternate(int(x))) for x in r["options"]]
        opts = diff(tokens[0], encode(other))
        check(
            len(span) == len(opts) == 8
            and span[-1] < opts[0]
            and index[0] < opts[0] - 1,
            "unexpected digit positions",
        )
        check(
            (span[0] > index[0] if r["order"] == "after" else span[-1] < index[0]),
            "wrong order",
        )
        groups[r["id"]] = {
            "ids": [row["id"] for row in quartet],
            "length": len(tokens[0]),
            "bounds": [label[0], index[0], span[0], span[-1], opts[0]],
        }
    return groups
