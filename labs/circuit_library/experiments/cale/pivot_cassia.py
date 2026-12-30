"""Preregister natural interchanges at one up row and its three incoming writes."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778593
FAMILY = old.FAMILY
READER = "4a0112d314c4410ff0f16f045a0e32d2a26898178892900f00cf2e7e0189801a"
GROUPS = old.GROUPS
CONTEXTS = ("edge", "middle", "repeat")
LABELS = old.LABELS
POSITIONS = ((0, 5), (2, 3), (2, 3))
CUE = {0: ("first", 1118), 2: ("third", 4688), 3: ("fourth", 11400), 5: ("last", 1483)}
MOVES = ("up", "gate", "both", "cut")
EDGES = ("A", "M", "T")
PATHS = (*EDGES, *("need" + e for e in EDGES))
FIELDS = ("B", "gap", "margin", "strict")
FAMILIES = {"rotate": (0, 1, 2), "peer": (0, 3, 4), "same": (0, 5, 1)}
ROUTES = {"rotate": (0, 1, 2), "same": (0, 3, 1)}
TAILS = 24 * 2 * 6 * (11 * len(FIELDS) + 2 * len(PATHS) * (len(FIELDS) + 1))
PLAN = {
    "study": 593,
    "seed": SEED,
    "prior": lab_plan.digest(old.PLAN),
    "reader": READER,
    "channels": GROUPS,
    "scenarios": CONTEXTS,
    "positions": POSITIONS,
    "templates": old.TEMPLATES,
    "cues": CUE,
    "moves": MOVES,
    "paths": PATHS,
    "fields": FIELDS,
    "families": FAMILIES,
    "routes": ROUTES,
    "family": FAMILY,
    "tails": TAILS,
    "593": "Freeze the single up140 reader, no refitting. Two independent 96-stem panels per scenario and two wordings. Exchange positions 1/6 or 3/4, then repeat 3/4 with another B at 5. Cross both B placements with both questions per stem. All 4608 prompts, no exclusion. Count strict top, ties, both binary error types, reader follow-task vs follow-top on those errors. Readout transfer requires >=87/96 each slice and >=21/24 in all quarters. Report subthreshold and repeated-letter cases separately.",
    "594": "Holding the native receiver fixed, transplant post-SiLU, up, or their product at shared channel 140 from the alternate cue on the identical list. Same-answer control changes cue AND swaps the queried letters to keep the exact answer. Physically zero the up row, check zero product equivalence and restore it from the old bundle. Compare the actual shared output displacement to its +/- quarter turns and to the directions of two other down columns 386 and 119 with signed length matched after BF16. Verify full hidden, shared, logits and matrix restoration. Report changes from original in B, B minus paired competitor, true margin, strict correctness. No claim of correction from logits.",
    "595": "Reconstruct the native 39 expert input from A (38 pre-MLP residual), M (38 MLP write), T (39 attention write). Swap a single write from the opposite question, then hold that write back in an otherwise complete donor. Compare the latter to full transfer. Feed only resulting up140 through the host gate with all other channels fixed. Use same-answer substitutions and positive/negative equally long rotated writes. Reconstruct both endpoints. Require independent sign evidence for isolation and removal, both at up and at B, separately per write. Complement is tested from the other endpoint. This tests contributions at those boundaries, not the entire upstream generator.",
    "596": "Use raw effect times +1 if host B else -1 on B and paired gap, native sign for margin and strict. Use opposite orientation for up shift (+ means toward donor class). Predict up transfer positive and B change positive (a suppressive B contribution), alternative B negative (support), compare gate and product separately. Require same polarity beyond absolute paired controls in both placements, both queries and both wordings and panels within a scenario. Each slice needs both donor and host and answer-preserving donor >=80/96 strict and >=17/24 every quarter and positive mean margins each quarter. Physical cut host only. Norms 0.95 to 1.05 and abs rotation cosine <=0.05 per worker/placement after BF16, exact one-sided paired sign tests vs 0 and both controls at .025/131072, positive sign balance in each quarter, paired bootstrap 10000. Failed slices descriptive only. Count gains and losses separately.",
}


def indices(i):
    return i // 12, i // 4 % 3, i // 2 % 2, i % 2


def position(i):
    return POSITIONS[indices(i)[1]][i % 2]


@lru_cache(maxsize=1)
def stems():
    _, six, _ = old.old.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in old.old.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in old.words(i) for x in pair)
    seen = {frozenset(c.upper() for c in word) for word in six}
    rng = random.Random(SEED)
    out = []
    for k in range(6):
        a, b = POSITIONS[k % 3]
        batch = []
        for _ in range(100000):
            w = rng.sample(string.ascii_uppercase[4:], 6)
            w[a] = "B"
            if k % 3 == 2:
                w[4] = "B"
            key = frozenset(w)
            if key in seen:
                continue
            seen.add(key)
            first = "".join(w)
            w[a], w[b] = w[b], w[a]
            batch.append((first, "".join(w)))
            if len(batch) == 96:
                break
        check(len(batch) == 96, "fresh letter sets")
        out.append(batch)
    return out


def words(i):
    return stems()[i // 4]


def encode(tok, job):
    task = old.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(24):
        cue, token = CUE[position(i)]
        template = ((old.TEMPLATES[i // 2 % 2], (cue, "last")),)
        ref = task(tok, "ABCDEF", template)[0]
        check(len(ref) == 64 and ref[23] == token, "cue")
        rows = []
        for pair in words(i)[job::3]:
            for w in pair:
                seq = task(tok, w, template)[0]
                expected = ref.copy()
                expected[40:56:3] = [ord(c) - 33 for c in w]
                check(seq == expected, "token alignment")
                rows.append(seq)
        check(len(rows) == 64, "coverage")
        out.append(rows)
    return out


@lru_cache(maxsize=1)
def spec():
    v = old.spec()
    check(
        v == json.loads((ROOT / "pivot-caraway-inputs.json").read_bytes())
        and TAILS <= FAMILY,
        "prior design",
    )
    return {
        "index": v["index"],
        "previous": lab_plan.digest(v),
        "plan": lab_plan.digest(PLAN),
        "block": 0,
        "pairs": lab_plan.digest(stems()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
