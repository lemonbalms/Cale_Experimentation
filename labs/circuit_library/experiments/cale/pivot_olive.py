"""Freeze a second decoder contrast and test two physically split modules."""

import itertools
import json
import random
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_teak as old
from experiments.cale.causal_stats import check

ROOT, PRIOR, FRAMES = old.ROOT, old.PRIOR, old.FRAMES
ARMS, FULL, NATIVE = old.ARMS, old.FULL, old.NATIVE
METRICS, PANELS, NULLS = old.METRICS, old.PANELS, old.NULLS
SEED = 874217
FAMILY = 131072
AC = [494, 58, 129, 138, 167, 365, 446, 308]
AC_MATCH = [244, 177, 286, 223, 381, 203, 396, 20]
MODULE = "f12416548021bf5c772362db4c68e26fe53e0f84e26fd2d1a8a2125a61aa6546"
SETS = ("AC", "BD", "ACmatch", "BDmatch", "ACone", "ACrest", "BDone", "BDrest")
SOURCES = ("s0", "s1", "s2", "s3", "all", "attn")
MOUNTS = ("joint", "sum", "cut")
EDGES = {"open": ("start", "only"), "block": ("except", "end"), "cut": ("zero", "end")}
PLAN = {
    "index": 493,
    "panels": PANELS,
    "seed": SEED,
    "family": FAMILY,
    "frames": FRAMES,
    "sets": SETS,
    "sources": SOURCES,
    "mount": MOUNTS,
    "edges": EDGES,
    "metrics": METRICS,
    "ac": AC,
    "match": AC_MATCH,
    "module": MODULE,
    "493": "Freeze previous AC channels and file digest. Use 96 new BD stems, four last wordings only, to repeat the 489 screening rule on B minus D. Seal top 1, 8 and norm matched controls. Use two new AC and two new BD panels of 96 stems each. Each stem has both endings. First and last questions assessed separately.",
    "494": "Replace the layer 39 shared expert for all 4096 positions in each held-out batch. Read back eight BF16 rows per matrix from a separate artifact verified against the intact expert. Zero corresponding rows and columns in the remainder. Reinsert products and output columns before one projection, add separately projected outputs in BF16, or omit the eight. Compare exact final states and all last-token logits to intact, record top-1 changes and maximum absolute deviation. Restore original and verify undo. Require exact equality on every held-out row to call an exact replay.",
    "495": "Separately on the last token, use natural host background. Start with the peer product vector. Open selected host products alone, restore selected from complement swap, or restore from zero. Include top one, remaining seven, both eight-channel modules and both norm controls. Exchange just one of four input streams, all four with attention fixed, or attention alone. Keep only resulting changes in the top channel or remaining seven, holding all other outputs and direct path at host. Score restoration. Verify full donor and undo. This isolates paths into the product, not the origin of the cue.",
    "496": "Score as in 489 with exact paired sign tests, host minus rival gap, true target margin and strict win. Require eligibility, positive net per block and p<.025/131072 for each sign separately against zero and both absolute hidden rotations. For eight require beating absolute norm control too. Report superiority over opposite module separately, requiring both modules and both norm controls geometrically valid. Each claim requires all four wordings separately on both panels of a pair. Bootstrap 10000 paired stem draws with wordings together. 32 frames * 2 endings * 3 metrics * 2 signs * (49 effects * 3 controls + 6 matched + 6 cross) = 61056 one-sided tails.",
}


def select(totals, norms):
    bd = old.select(totals, norms)
    b = bd["eight"]
    return dict(
        zip(
            SETS,
            (AC, b, AC_MATCH, bd["match"], AC[:1], AC[1:], b[:1], b[1:]),
            strict=True,
        )
    )


def history():
    seen = old.history()
    for v in old.pairs()[96:]:
        check(old.remember(seen, v), "489 history")
    return seen


@lru_cache(maxsize=1)
def pairs():
    seen = history()
    rng = random.Random(SEED)
    ac = []
    for v in list(old.old.old.capacity.candidates())[672:]:
        if old.remember(seen, v):
            ac.append(rng.sample(v, 2))
        if len(ac) == 192:
            break
    check(len(ac) == 192, "new AC")
    rows = []
    alphabet = "EFGHIJKLMNOPQRSTUVWXYZ"
    pool = [(m, *k) for m in "AC" for k in itertools.combinations(alphabet, 3)]
    rng.shuffle(pool)
    extra = [("A", "C", *k) for k in itertools.combinations(alphabet, 2)]
    rng.shuffle(extra)
    pool.extend(extra)
    plain = list(itertools.combinations(alphabet, 4))
    rng.shuffle(plain)
    pool.extend(plain)
    for seq in pool:
        if len(rows) == 288:
            break
        if frozenset(seq) in seen[2]:
            continue
        v = rng.sample(seq, 4)
        if v[-1] in "AC":
            j = next(j for j, c in enumerate(v) if c not in "AC")
            v[j], v[-1] = v[-1], v[j]
        for first in rng.sample(alphabet, len(alphabet)):
            if first in v:
                continue
            pair = [first + "".join(v) + c for c in "BD"]
            if old.remember(seen, pair):
                rows.append(rng.sample(pair, 2))
                break

    check(len(rows) == 288, f"new BD {len(rows)}")
    rng.shuffle(rows)
    return rows[:96] + ac + rows[96:]


@lru_cache(maxsize=1)
def spec():
    ref = old.spec()
    check(
        ref == json.loads((ROOT / "pivot-teak-inputs.json").read_bytes()),
        "489 reference",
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
