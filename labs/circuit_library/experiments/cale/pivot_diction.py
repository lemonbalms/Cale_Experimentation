"""Reciprocal single-token transfer at the two late value sites."""

import json
from functools import lru_cache
from itertools import product

from experiments.cale import lab_plan
from experiments.cale import pivot_phrasing as prev
from experiments.cale.causal_stats import check

ROOT, READS, HEADS, PANELS = prev.ROOT, prev.READS, prev.HEADS, prev.PANELS
SEED, DRAWS, FAMILY, CELLS = 778698, 10000, 524288, 24
# Consecutive quadruples have identical letters and metadata.
FRAMES = tuple(prev.FRAMES[i] for i in (0, 4, 5, 1))
WATCH = (17, 18, 23, 34, 38, 40, 55, 58, 59, 60, 61, 63)
REGIONS = {"word": (18,), "late": (58, 61), "early": (34, 38), "markers": (59, 60)}
FACTORS = "QGKV"
CUBE = tuple(
    "".join(c for j, c in enumerate(FACTORS) if (i >> j) & 1) or "home"
    for i in range(16)
)
PATCHES = {
    **{k: ("kv", v) for k, v in REGIONS.items()},
    "keyLate": ("k", REGIONS["late"]),
    "valueLate": ("v", REGIONS["late"]),
}
MASKS = (*CUBE, *PATCHES, *("except." + k for k in PATCHES))
FULL = CUBE[15]


def complement(m):
    if m in CUBE:
        return CUBE[15 - CUBE.index(m)]
    if m in PATCHES:
        return "except." + m
    check(m.startswith("except.") and m[7:] in PATCHES, "mask")
    return m[7:]


# Q/K indicate where the question comes from after wording transplantation.
# The last bit of the eight contrasts selects the 58 vs 61 cue swap.
TERMS = tuple(product((0, 1), (0, 1), (58, 61)))
OPTIONS = ("same", "opposite", *TERMS)
RESTORE = {
    "user": (58,),
    "assistant": (61,),
    **{s: REGIONS[s] for s in ("late", "early", "markers")},
}


def arm(m, k):
    if k == "same" and m == "home":
        return "native"
    return m + "." + (k if isinstance(k, str) else "".join(map(str, k)))


NAMES = tuple(arm(m, k) for m in MASKS for k in OPTIONS) + tuple(
    "back." + s for s in RESTORE
)
STAGES = ("post", "live", "fixed", "runner", "runnerFixed")
EFFECTS = ("lead", "damage")
MEASURES = ("put", "back", "putHalf", "backHalf", "turn", "return")
KEYS = (
    "positive",
    "negative",
    "home",
    "away",
    "shift",
    *(m + "." + k for m in MASKS if m not in ("home", FULL) for k in MEASURES),
    *(
        m + "." + way + "." + s
        for m in ("late", "keyLate", "valueLate")
        for way in ("put", "back")
        for s in ("early", "markers", "word")
    ),
    *("phi." + m for m in FACTORS),
)
# 24 paired cells across both backgrounds, plus the two order-specific splits.
TAILS = 2 * 24 * 3 * len(STAGES) * len(EFFECTS) * len(KEYS)
PLAN = {
    "seed": SEED,
    "frames": FRAMES,
    "watch": WATCH,
    "masks": MASKS,
    "controls": PATCHES,
    "order": FACTORS,
    "restore": RESTORE,
    "prior": lab_plan.digest(prev.PLAN),
    "states": NAMES,
    "grid": TERMS,
    "effects": EFFECTS,
    "keys": KEYS,
    "stages": STAGES,
    "family": FAMILY,
    "draws": DRAWS,
    "tails": TAILS,
    "698": "192 new letter sets in two independent 96-set blocks. Both original backgrounds, positions counted from zero. Wording changes token 18 only, cue changes token 23 only. Record incoming residual distances at each layer through 35, without treating their first change as a causal mediator. Replicate positive mean list lead and negative mean sequence lead, testing their positive paired difference separately for every cue, background, unequal panel and block. Main tests average placements within stem. Test both placements separately as sensitivity. BB/XX descriptive.",
    "699": "Replay layer 35 at position 63. Use only head 7 after gating. For each recipient and its opposite-question partner, take Q,G,K,V independently from the opposite wording at matching question. Replay all 16 subsets and six positional patches with exact complements. Lead is J58 minus J61. Evaluate eight signed corners where V swaps with opposite cue at only 58 or only 61, Q and K either original or opposite cue, G retained within wording mask. Damage is same minus opposite QKV gap at the same gate. Natural and fully exchanged endpoints must reproduce both head vectors exactly. Suffix and residual stay with recipient.",
    "700": "F(mask) is list minus sequence. Total shift F(home) minus F(full). For each mask put=F(home)-F(mask), back=F(complement)-F(full). Test put and back, each minus half total, -F(mask), F(complement), and signed four-factor Shapley contributions. Path gate requires original signs in mean, positive paired home and negative full, positive shift and both transfers, both half tests, and sign reversal and return. For late site attribution also beat token 18, 34+38 and 59+60 joint KV controls for both transfers. Require all 16 unequal cells. Keep partial effects and failed tests. Test lead as primary. Damage is a distinct secondary effect with no predicted orientation.",
    "701": "Primary target minus opposite endpoint on live decoder, diagnostic fixed MLP35 and postgate linear readout. For runner compare target to the original vocabulary second ID frozen per input before edits, keeping ties for second flagged. For runner tests use only original unique wins shared by both wordings per cue and placement. Zero other differences so ties drop from sign test. Report coverage and conditional means separately. Compare unique wins lost, ties, displacement of runner and original endpoint, same-input rescues and new losses when restoring V58, V61, pair and controls. Test runner shifts separately, never infer a changed winner from a margin. Sparse event counts descriptive.",
    "rules": "Use identical cohort and weights across shards, no early stopping. All eight original cells per context, block and panel eligible (>=80/96 and every quarter >=17/24 with positive mean margin). Signed one-sided tests require positive mean, positive net sign count in each quarter and exact non-tie sign tail below .025/524288. Pair by stem within block for 10000 bootstrap draws. Full grid of directions frozen including diagnostics. No retraining.",
}


@lru_cache(maxsize=1)
def stems():
    reference = prev.previous
    prior = reference.previous
    extra = list(prev.stems())
    for _ in range(5):
        extra.extend(prior.stems())
        prior = prior.last
    used = {
        frozenset(w)
        for s in reference.stems()
        for row in reference.pairs.layouts(s)
        for w in row
    }

    def clean(w):
        rows = prev.variants(w)
        return () if any(frozenset(x) in used for row in rows for x in row) else rows

    return reference.reserve.reserve(SEED, extra, layouts=clean)


class Shard:
    ROOT, CELLS, NAMES, READS, HEADS = ROOT, CELLS, NAMES, READS, HEADS
    position = staticmethod(prev.position)

    def __init__(self, j):
        check(type(j) is int and 0 <= j < 2, "context")
        self.part = j
        self.PLAN = dict(PLAN, study=698 + j, background=j)
        self.inputs = f"pivot-diction-{j}-inputs.json"

    def indices(self, i):
        check(type(i) is int and 0 <= i < CELLS, "row")
        return i // 12, i // 4 % 3, i // 2 % 2, i % 2

    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]

    rival = prev.Shard.rival

    def encode(self, tok, job):
        check(job in (0, 1, 2), "job")
        prev.sites.lines.verify_tokens(tok)
        encode = prev.templates.task.encode
        out = []
        for i in range(CELLS):
            _, _, w, q = self.indices(i)
            template = ((FRAMES[self.part * 2 + w], (("first", "last")[q], "last")),)
            row = [
                encode(tok, word, template)[0]
                for pair in self.words(i)[job::3]
                for word in pair
            ]
            check(len(row) == 64 and all(len(r) == 64 for r in row), "shape")
            for delta, bit, place in ((1, q, 23), (2, w, 18)):
                if bit:
                    for a, b in zip(row, out[i - delta], strict=True):
                        check(
                            [
                                j
                                for j, (x, y) in enumerate(zip(a, b, strict=True))
                                if x != y
                            ]
                            == [place],
                            "one token",
                        )
            out.append(row)
        return out

    def spec(self):
        prior = [prev.Shard(j).spec() for j in range(4)]
        check(
            all(
                v == json.loads((ROOT / prev.Shard(i).inputs).read_bytes())
                for i, v in enumerate(prior)
            )
            and TAILS < FAMILY,
            "sealed prior",
        )
        return {
            "index": prior[0]["index"],
            "block": self.part,
            "plan": lab_plan.digest(self.PLAN),
            "previous": lab_plan.digest(prior),
            "pairs": lab_plan.digest(stems()),
        }


def shard(dest):
    d = Shard(int(dest.name.split("-")[-1]) - 698)
    check(dest.name == f"pivot-{698 + d.part}", "folder")
    return d


if __name__ == "__main__":
    for j in (0, 1):
        part = Shard(j)
        with (ROOT / part.inputs).open("x") as f:
            print(json.dumps(part.spec(), indent=2), file=f)
