"""Confirm the key-dependent reversal on fresh lists and localize its token sources."""

import json
import random
import string
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_fjord as last
from experiments.cale.causal_stats import check

ROOT, caraway, chervil = last.ROOT, last.caraway, last.chervil
CUE, variants, position = last.CUE, last.variants, last.position
FRAMES, LABELS, CODES = last.FRAMES, last.LABELS, last.CODES
SEED = 778653
CELLS, HEADS, READS = last.CELLS, last.HEADS, last.READS
DRAWS, FAMILY = last.DRAWS, last.FAMILY
indices = last.indices
GROUPS = ("cue", "ends", "middle", "rest")
MATCHED = ("inner", "next")
REGIONS = GROUPS + MATCHED
SUBSETS = {
    "cue": (23,),
    "ends": (40, 55),
    "middle": (43, 46, 49, 52),
    "inner": (43, 52),
    "next": (41, 56),
}
ALL = tuple(range(64))
SUBSETS["rest"] = tuple(
    i for i in ALL if i not in set().union(*(SUBSETS[k] for k in GROUPS[:-1]))
)
SITES = {
    "none": (),
    "all": ALL,
    **SUBSETS,
    **{"no_" + k: tuple(i for i in ALL if i not in v) for k, v in SUBSETS.items()},
}
BINARY = ("none", "all")
# Primary gate is the recipient gate. Opposite gate tests the full reversal.
PAIRS = tuple(
    dict.fromkeys(
        [
            *((s, t) for s in SITES for t in BINARY),
            *((s, t) for s in BINARY for t in SITES),
            *((s, t) for s in GROUPS for t in GROUPS),
            *(("no_" + s, "no_" + s) for s in GROUPS),
        ]
    )
)
CORNERS = tuple(
    (q, g, k, v)
    for g in (0, 1)
    for k, v in PAIRS
    for q in (0, 1)
    if not g or (k in BINARY and v in BINARY)
)
STAGES = ("pre", "post", *READS)
PANELS = ("BX/XB", "BB/XX", "XY/YX")


def arm(h, q, g, k, v):
    if (q, g, k, v) == (0, 0, "none", "none"):
        return "native"
    return f"h{h}q{q}g{g}-{k}-{v}"


NAMES = tuple(dict.fromkeys(arm(h, *args) for h in HEADS for args in CORNERS))
MODES = ("key", "value", "both")
# Two signs for each registered comparison. Count all heads and readouts.
COMPARE = (
    "whole",
    "flip",
    "gate",
    "gateFlip",
    "peer",
    "peerGate",
    *(
        f"{mode}.{effect}.{s}"
        for mode in MODES
        for effect in ("put", "back")
        for s in (GROUPS if mode == "both" else REGIONS)
    ),
    *(
        f"{mode}.{effect}.{ref}"
        for mode in MODES
        for effect in ("putExcess", "backExcess")
        for ref in (("peer",) if mode == "both" else ("peer", "inner", "next"))
    ),
)
TAILS = 48 * len(HEADS) * len(STAGES) * len(COMPARE) * 2
PLAN = {
    "study": 653,
    "seed": SEED,
    "prior": lab_plan.digest(last.PLAN),
    "templates": FRAMES,
    "heads": HEADS,
    "sites": SITES,
    "corners": CORNERS,
    "stages": STAGES,
    "contrasts": COMPARE,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "653": "New two blocks of 96 stems with no shared letter sets from preceding studies, including 643 recipients and providers and 648. Same two question templates and both questions. BX/XB primary, XY/YX replication, BB/XX equal-end control. Positions zero based. Freeze 7 and 6. No selection on these items.",
    "654": "Within a same-list cue pair replay the last query Q and gate G, and site-specific raw keys K and values V. Keep the recipient indexer. Capture pre-gate via verified unit gate. Require exact ordinary sigmoid reconstruction at every tested corner and exact paired natural endpoints. Transfer only one post-gate head into original residual, then recompute 35 MLP (primary) or freeze its write. Recompute 36-39 always. Exact unhook, prefixes, permutation and logit rollback. Local pre/post diagnostic is the dot product with the unembedding difference through the head projection columns, without RMS, gains or later layers. Never treat it as final logits.",
    "655": "Let f be target minus rival gap. At fixed gate and key k, I(k,v)=f(1,k,none)+f(0,k,v)-f(1,k,v)-f(0,k,none). J(k,v)=I(k,v)-I(none,v). Confirm the 648 reversal for V=all, both gates: I(none)<0<I(all) in all 16 condition means with positive J sign test in each. Report per-input flips separately. Stronger item test on flip indicator minus 0.5. Compare J7-J6 in both directions. No unique head claim from larger means.",
    "656": "At native G take J(all,all) as total. For key, value and joint site roles compare J(s,all), J(all,s), J(s,s) to zero for insertion and full minus complementary J for restoration. Primary location hypothesis is endpoints. Compare endpoints minus both same-count controls separately for key and value, and minus same-role sibling for all three. Require full reversal plus positive insertion and restoration in all cells, matched controls too for K or V specificity. Sibling and local stages are additional gates, not substitutes. Other regions and full 4x4 key/value map descriptive. Non-additivity allowed.",
    "657": "All tests require both native questions >=80/96 sole wins, >=17/24 with positive mean margin in each quarter. Per contrast exact one-sided sign test excluding ties p<.025/524288 plus positive mean and each quarter net positive. No discards. Generalization needs all 16 live cells in each unequal-end panel separately. BB/XX cannot establish order. Report matched losses, recoveries and new losses after putting back sites of a fully exchanged QKV head with native gate. Bootstrap 10000 paired resamples within blocks. Distinguish mediation from persistent storage. Report negative results and no new thresholds.",
}


@lru_cache(maxsize=1)
def stems():
    return reserve(SEED, ())


def reserve(seed, extra, *, width=6, layouts=variants, expected=4):
    _, six, _ = chervil.history()
    for a in range(2):
        for b in range(2):
            six.update(frozenset(x) for pair in chervil.words(a, b) for x in pair)
    for i in range(0, 24, 6):
        six.update(frozenset(x) for pair in caraway.words(i) for x in pair)

    six.update(
        frozenset(w)
        for s in last.last.stems()
        for pair in last.last.layouts(s)
        for w in pair
    )
    six.update(frozenset(w) for s in last.stems() for pair in variants(s) for w in pair)
    study = last.old
    for _ in range(12):
        six.update(
            frozenset(x) for w in study.stems() for pair in variants(w) for x in pair
        )
        study = study.old
    six.update(frozenset(x) for panel in study.stems() for pair in panel for x in pair)
    seen = {frozenset(c.upper() for c in word) for word in six}
    seen.update(frozenset(w) for s in extra for pair in variants(s) for w in pair)
    rng = random.Random(seed)
    out = []
    for _ in range(200000):
        w = "".join(rng.sample(string.ascii_uppercase[4:], width))
        fresh = {frozenset(x) for pair in layouts(w) for x in pair}
        if len(fresh) == expected and seen.isdisjoint(fresh):
            out.append(w)
            seen.update(fresh)
            if len(out) == 192:
                return out
    raise RuntimeError("not enough disjoint sets")


@lru_cache(maxsize=CELLS)
def words(i):
    block, c, _, _ = indices(i)
    return [variants(s)[c] for s in stems()[96 * block : 96 * (block + 1)]]


def rival(i):
    b, c, _, q = indices(i)
    return [
        [
            w[5 * (1 - q)] if c not in (1, 4) else ("B" if z else s[4])
            for z, w in enumerate(row)
        ]
        for row, s in zip(words(i), stems()[96 * b : 96 * (b + 1)], strict=True)
    ]


def encode(tok, job, *, cohort=words, cells=CELLS, indexer=indices):
    task = caraway.prompts.prev.prev.prev.p.task.encode
    out = []
    for i in range(cells):
        cue, token = CUE[position(i)]
        template = ((FRAMES[indexer(i)[2]], (cue, "last")),)
        ref = task(tok, "ABCDEF", template)[0]
        check(len(ref) == 64 and ref[23] == token, "cue")
        rows = []
        for pair in cohort(i)[job::3]:
            for w in pair:
                seq = task(tok, w, template)[0]
                expected = ref.copy()
                expected[40:56:3] = [ord(c) - 33 for c in w]
                check(seq == expected, "token alignment")
                rows.append(seq)
        check(len(rows) == 64, "coverage")
        out.append(rows)
    for i in range(0, cells, 2):
        for a, b in zip(out[i], out[i + 1], strict=True):
            check(
                [n for n, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                == [23],
                "cue only",
            )
    return out


@lru_cache(maxsize=1)
def spec():
    v = last.spec()
    check(
        v == json.loads((ROOT / "pivot-fjord-inputs.json").read_bytes())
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
