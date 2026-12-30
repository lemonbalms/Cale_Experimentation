"""Preregister two origins for path-specific SiLU and cross-product deletion."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_plum as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
PANELS, NULLS, METRICS = old.PANELS, old.NULLS, old.METRICS
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
SEED = 804910
FAMILY = 262144
GROUPS = tuple(f"c{k}" for k in range(8)) + ("rest",)
MASKS = (0, 1, 4, 8, 5, 9, 12, 13)
ORIGINS = {"switch": (0, 1, 4, 8, 13), "native": (13, 12, 9, 5, 0)}
TERMS = ("upstream", "curve", "cross", "total")
EDGES = ("restore", *(o + "_" + t for o in ORIGINS for t in TERMS))
TESTS = (*EDGES, *(o + "_contrast" for o in ORIGINS))
PLAN = {
    "index": 501,
    "seed": SEED,
    "family": FAMILY,
    "panels": PANELS,
    "frames": FRAMES,
    "metrics": METRICS,
    "origins": ORIGINS,
    "groups": GROUPS,
    "tests": TESTS,
    "AC": old.old.AC,
    "BD": old.BD,
    "501": "Freeze all eight columns per pair from 493, independently and the last seven together. Two new 96-list panels per letter pair with 497 exclusions extended through 500. Disclose historical unordered suffix reuse. No screening. Real final token layer 39 attention held at host. All eight subsets of streams 0,2,3 only. Keep stream 1 at host. Involution, live features, products, undo, weights, scoring and eligibility as in 497.",
    "502": "For each origin, take the real BF16 pre-SiLU gate a, up b and rounded product P. Compute FP64 f=SiLU on these inputs. A,B equal the origin plus summed single-stream changes. U=f(a_joint)b_joint-f(A)B. C=(f(A)-f(a0)-sum(df_i))*B. X=sum_{i!=j}df_i*db_j. Compare T=P_joint-P0-sum(dP_i) to U+C+X, with an independently measured rounding residual. This allocation is ordered. It tests finite differences including all orders >=2, not a pure third derivative.",
    "503": "Replace only the named column(s) at the product. From the switched endpoint remove U,C,X or T individually. From the untouched natural endpoint use the reverse origin and remove the same four terms individually. Preserve all other channels, attention, residual, routed experts, shared and write gates. Round the change once to BF16 at the product. Verify undo from the removed value and saved actual delta through full logits, test host minus switched too. Hypothesis C favors curve, A and D favor cross. Alternatives include only inherited interactions, numerical resolution, orientation dependence and rival changes.",
    "504": "Score switched deletion minus switch, native minus native deletion and native minus switch. Compare each effect and curve minus cross with zero and both absolute oriented rotation controls (matched as in 497). Rotate from switch on switched edits and restore, from native on natural deletions. Compare both signs, four wordings, each ending and cue, 96 paired lists, four blocks of 24 each with net positive signs, exact one-sided p<.025/262144. Each claim requires both fresh panels and all four wordings. 32 frames x 2 sides x 9 groups x 11 contrasts x 4 metrics x 6 tails = 152064. Pair, fixed, full and strict win reported separately. Require both fixed and full margins for robust margin claim. Require both endpoints to generalize across origins. Bootstrap 10000 draws resampling lists with wordings together. No inference from non-replication alone.",
}


def columns(i):
    ids = old.columns(i)
    return ids["one"] + ids["rest"]


def members(group):
    check(group in GROUPS, "channel group")
    return list(range(1, 8)) if group == "rest" else [int(group[1])]


def history():
    five, six, middle = old.history()
    for a, b in old.pairs():
        check(
            frozenset(a[:5]) not in five and frozenset(a[1:5]) not in middle,
            "497 overlap",
        )
        five.update(frozenset(x) for x in (a[:5], a[1:], b[1:]))
        six.update(map(frozenset, (a, b)))
        middle.add(frozenset(a[1:5]))
    return five, six, middle


@lru_cache(maxsize=1)
def pairs():
    five, six, middle = history()
    pool = list(itertools.combinations("EFGHIJKLMNOPQRSTUVWXYZ", 4))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    rows = []
    for k in range(384):
        label = PANELS[k % 4][:2]
        while pool:
            seq = pool.pop()
            m = frozenset(seq)
            if m in middle:
                continue
            letters = "EFGHIJKLMNOPQRSTUVWXYZ"
            for first in rng.sample(letters, len(letters)):
                prefix = m | {first}
                full = {prefix | {c} for c in label}
                if first in m or prefix in five or not full.isdisjoint(six):
                    continue
                stem = first + "".join(rng.sample(seq, 4))
                rows.append([stem + c for c in rng.sample(label, 2)])
                five.add(prefix)
                six.update(full)
                break
            else:
                continue
            break
        check(len(rows) == k + 1, "unused lists")
    return [pair for j in range(4) for pair in rows[j::4]]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-plum-inputs.json").read_bytes()),
        "497 reference",
    )
    return {
        "index": ref["index"],
        "block": 0,
        "previous": lab_plan.digest(ref),
        "plan": lab_plan.digest(PLAN),
        "pairs": lab_plan.digest(pairs()),
    }


if __name__ == "__main__":
    print(json.dumps(spec(), indent=2))
