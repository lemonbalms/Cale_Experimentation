"""Read back the frozen role vector. No re-estimation on this panel."""

import json
import random
from functools import lru_cache
from itertools import combinations

from experiments.cale import lab_plan
from experiments.cale import pivot_relays_bundle as bundle
from experiments.cale import pivot_scanways as prev
from experiments.cale.causal_stats import check

p = prev.prev
ROOT = p.ROOT
SEED, DRAWS, FAMILY = 778753, 10000, 4096
ANCHORS = tuple(i for i, (ctx, n, u) in enumerate(p.ROWS) if ctx == 1 and n % 4 == 2)
TASKS = {
    "en": "In the sequence below, print the first letter only. Respond with a single uppercase letter.",
    "py": "In Python, evaluate a[0] for list a. Reply with one uppercase letter.",
    "ko": "목록의 첫 번째 원소를 고르세요. 대문자 하나만 답하세요.",
    "max": "In the sequence below, print the largest digit only. Respond with a single numeric digit.",
}
ROLES = ("absent", "answer", "distractor")
FRESH = tuple(
    (task, role, side)
    for task in ("en", "py", "ko")
    for role in ROLES
    for side in range(1 if task == "ko" else 2)
) + (("max", "numeric", 0),)
ARMS = (
    "native",
    "mean",
    "only59",
    "only60",
    "negative",
    "rotation",
    "swap",
    "scaled60",
)
N = len(ANCHORS) + len(FRESH)
CALLS = tuple(N * (3 + int(i >= 34) * (len(ARMS) - 1)) for i in range(40))
PLAN = {
    "prev": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "bundle": bundle.SHA,
    "anchors": ANCHORS,
    "rows": FRESH,
    "tasks": TASKS,
    "arms": ARMS,
    "calls": CALLS,
    "draws": DRAWS,
    "family": FAMILY,
    "753": "Load only the frozen 128 KiB direction, no donor or paired recipient data in the intervention. Recompute all 768 archived pairs for second sequence-first from 745 in both directions. Require exact original vocabulary hashes, native, mean, negative, rotation and position-exchange score records. Validation compares after the run only.",
    "754": "192 independent sets in two ordered blocks, one first-item answer per set. U absent, U required, U at opposite end. Same items under English ordinal, explicit Python indexing and Korean ordinal instructions. Also 192 different unordered sets of six digits with a numerical maximum answer. All 64 tokens, last six tokens fixed. Toggle uppercase vs capital for English and Python, both directions. Add the forward mean on the unpaired rows. No new tuning.",
    "755": "For U-C and gold minus U in absent and distractor rows, U-C only when gold is U. Require mean recovery above half of the paired wording change, beating negative, 90 degree rotation and site-swap. Separately test position 60 alone vs full loaded intervention: R above half, 59 below half, 60 greater than 59. Also report rescaling 60 to the joint norm. For unpaired rows measure position decomposition but no wording claim. No comparison to a zero denominator. Require both directions and both metrics where defined. Primary en absent. Cross-phrasing requires py too.",
    "756": "Per row and direction use exact one-sided nonzero sign tests p<.025/4096 on 192 independent sets with positive means in each 96 block and paired 10000 resamples within blocks. Require original >=80/96 in each block and >=17/24 and positive average margin per quarter. Report eligibility failures. Count strict full vocabulary wins, ties, gains, losses and matched changes. A single lost correct U or a lost correct transfer answer rules out a zero-loss deployment statement. No general safety claim even for zero observed losses. Compare U-C, gold minus inward and rank margins with and without the candidate descriptively.",
}


def panels(s):
    return (s, "U" + s[1:], s[:-1] + "U")


@lru_cache(maxsize=1)
def stems():
    item = prev
    extra = []
    for _ in range(11):
        extra.extend(item.stems())
        item = item.prev
    extra.extend(item.stems())
    ref = item.previous
    old = ref.previous
    for _ in range(5):
        extra.extend(old.stems())
        old = old.last
    exclude = {
        frozenset(w) for s in ref.stems() for row in ref.pairs.layouts(s) for w in row
    }
    exclude.update(frozenset(w) for s in extra for row in item.variants(s) for w in row)

    def fresh(s):
        if "U" in s or any(frozenset(w) in exclude for w in panels(s)):
            return ()
        return (panels(s),)

    return ref.reserve.reserve(SEED, extra, layouts=fresh, expected=3)


@lru_cache(maxsize=1)
def digits():
    rng = random.Random(SEED)
    groups = rng.sample(list(combinations("0123456789", 6)), 192)
    return ["".join(rng.sample(row, 6)) for row in groups]


def words(j, task, role):
    if task == "max":
        return digits()[j::3]
    return [panels(s)[ROLES.index(role)] for s in stems()[j::3]]


def encode(tok, job):
    check(job in range(3), "shard")
    old = p.encode(tok, job)
    check(
        lab_plan.digest(old)
        == json.loads((ROOT / "pivot-relays-tokens.json").read_bytes())[job],
        "archived prompts",
    )
    seq = [old[len(p.SOURCE) + n] for n in ANCHORS]
    for task, role, side in FRESH:
        text = TASKS[task].replace("uppercase", ("uppercase", "capital")[side])
        row = []
        for word in words(job, task, role):
            a = p.diction.prev.templates.task.encode(tok, word, ((text, ("", "")),))[0]
            check(
                len(a) == 64
                and a[40:56:3] == [ord(k) - 33 for k in word]
                and a[58:] == seq[0][0][58:],
                "alignment",
            )
            if side:
                b = seq[-1][len(row)]
                check(
                    [k for k in range(64) if a[k] != b[k]] == [31]
                    and b[31] == 38175
                    and a[31] == 6511,
                    "paired word",
                )
            if task == "en":
                check(
                    a[:40] == seq[side][0][:40] and a[56:] == seq[side][0][56:],
                    "same wording",
                )
            row.append(a)
        seq.append(row)
    check(len(seq) == 24 and all(len(r) == 64 for r in seq), "batches")
    return seq


def labels(j, row):
    if row < len(ANCHORS):
        ctx, n, _ = p.ROWS[ANCHORS[row]]
        return [
            [ord(w[0]) - 33, ord(w[1]) - 33, ord(w[-1]) - 33]
            for w in p.strings(ctx, n, j)
        ]
    task, role, _ = FRESH[row - len(ANCHORS)]
    out = []
    for w in words(j, task, role):
        a = sorted(w, reverse=True) if task == "max" else w
        out.append([ord(a[q]) - 33 for q in (0, 1, -1)])
    return out


def side(row):
    return (
        p.ROWS[ANCHORS[row]][2] if row < len(ANCHORS) else FRESH[row - len(ANCHORS)][2]
    )


@lru_cache(maxsize=1)
def spec():
    parent = prev.spec()
    check(
        parent == json.loads((ROOT / "pivot-scanways-inputs.json").read_bytes()),
        "prior",
    )
    return {
        "index": parent["index"],
        "previous": lab_plan.digest(parent),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest([stems(), digits()]),
    }


if __name__ == "__main__":
    body = json.dumps(spec(), indent=2)
    with (ROOT / "pivot-portage-inputs.json").open("x") as f:
        print(body, file=f)
