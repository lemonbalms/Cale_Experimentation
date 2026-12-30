"""Trace a frozen residual direction through the fully recomputed model tail."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_caraway as caraway
from experiments.cale import pivot_chervil as chervil
from experiments.cale import pivot_cress as old
from experiments.cale.causal_stats import check

ROOT = old.ROOT
SEED = 778601
FAMILY = old.FAMILY
LABELS, CONTEXTS, CODES = old.LABELS, old.CONTEXTS, old.CODES
CUE, FAMILIES, FIELDS = old.CUE, old.FAMILIES, old.FIELDS
AXIS = "e1301b7d43186155fe758b549f7bc09b034e12aeb45fcb81c11620aaad828d6a"
ARMS = ("axis", "right", "left", "peer386", "peer119")
# H includes all other mechanisms, U is up[140], G is activated gate[140].
VERTICES = tuple(f"{i:03b}" for i in range(8))
PAIRS = {
    "fixed": ("fixed", "000"),
    "up": ("010", "000"),
    "gate": ("001", "000"),
    "joint": ("011", "000"),
    "other": ("100", "000"),
    "live": ("111", "000"),
    "need_up": ("111", "101"),
    "need_gate": ("111", "110"),
    "need_joint": ("111", "100"),
}
SCALARS = ("old_up", "new_up")
TAILS = 24 * 2 * 2 * 6 * (len(PAIRS) * len(FIELDS) + len(SCALARS))
PLAN = {
    "study": 601,
    "seed": SEED,
    "previous": lab_plan.digest(old.PLAN),
    "axis": AXIS,
    "arms": ARMS,
    "pairs": PAIRS,
    "fields": FIELDS,
    "scalars": SCALARS,
    "tails": TAILS,
    "601": "Before any new measurements freeze the 597 mean derivative and compare it against both rotations and the two peer directions. New 192 disjoint stems split 96+96 with exactly the 597 grid and baseline gates. Edit only the final position of layer 38 pre-MLP residual using the opposite prompt's projection. Positive replication requires positive fixed gap and old_up in all BX/XB cells. Fixed means original M and T, only the changed up140 goes downstream.",
    "602": "For the identical edit recompute all paths from the 38 MLP, through 39 attention, routed and shared experts and the full vocabulary output. Test live gap with original target first, positive for reinforcement, negative for opposition. Report B logit oriented to correct class, strict wins, margin to strongest error. Claim live reinforcement only with unanimous positive gap. Explicitly allow null and reversal. Require unchanged prefix, permutation tests, exact inverse and full logit recovery.",
    "603": "Full 2x2x2 factorial with H = all other live changes, U = up140 and G = activated gate140. Isolate U, G, UG on native H. In live H, restore each or both and subtract restored from live. Predict positive up and need_up gaps and donor-oriented new_up. Also test joint and need_joint and other. Require both up-only contrasts plus new_up to call positive controlled transmission. Require both joint contrasts positive AND positive live to claim reinforcing channel. A null test alone cannot prove attenuation or equivalence. Verify direct down-projection input clamps on all axis batches.",
    "604": "Include same-letter BB/XX and no-B XY/YX tests and decompose all factorial interactions on gap by finite differences. Descriptive attenuation if both joint gap magnitudes are below half the respective up-only magnitude in all BX/XB cells. Track route-set change rates, ties, strict gains/losses. No causal attribution to routing alone. Use 10000 paired bootstrap draws, both one-sided exact sign tests vs zero and absolute controls, alpha .025/131072, positive balance in each quarter, two panels and two wordings. Require each cue >=80/96 strict and >=17/24 with positive mean true margin in every quarter, matched BF16 controls following 597. Report same and absent separately.",
}
indices, position, variants = old.indices, old.position, old.variants


@lru_cache(maxsize=1)
def stems():
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)
    six.update(
        frozenset(x) for panel in old.old.stems() for pair in panel for x in pair
    )
    six.update(frozenset(x) for w in old.stems() for pair in variants(w) for x in pair)
    seen = {frozenset(c.upper() for c in word) for word in six}
    rng = random.Random(SEED)
    out = []
    for _ in range(200000):
        w = "".join(rng.sample(string.ascii_uppercase[4:], 6))
        fresh = {frozenset(x) for pair in variants(w) for x in pair}
        if len(fresh) == 4 and seen.isdisjoint(fresh):
            out.append(w)
            seen.update(fresh)
            if len(out) == 192:
                return out
    raise RuntimeError("not enough disjoint sets")


def words(i):
    panel, c, _, _ = indices(i)
    return [variants(w)[c] for w in stems()[96 * panel : 96 * (panel + 1)]]


def rival(i):
    _, k, _, cue = indices(i)
    return [
        [
            (w[5 * (1 - cue)] if k != 1 else (x[4] if z == 0 else "B"))
            for z, w in enumerate(row)
        ]
        for row, x in zip(
            words(i), stems()[96 * (i // 12) : 96 * (i // 12 + 1)], strict=True
        )
    ]


def encode(tok, job):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(24):
        cue, token = CUE[position(i)]
        template = ((caraway.TEMPLATES[i // 2 % 2], (cue, "last")),)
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
        v == json.loads((ROOT / "pivot-cress-inputs.json").read_bytes())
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
