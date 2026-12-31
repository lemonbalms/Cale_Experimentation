"""A paired wording experiment. All four shards use identical new lists."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_graft as previous
from experiments.cale import pivot_newline as sites
from experiments.cale import pivot_newline_templates as templates
from experiments.cale.causal_stats import check

ROOT, SEED = previous.ROOT, 778694
HEADS, READS, PANELS = previous.HEADS, previous.READS, previous.PANELS
DRAWS, FAMILY = previous.DRAWS, previous.FAMILY
CELLS, SHARDS = 48, 4
MASKS = (0, 127, *(e ^ (1 << j) for j in range(7) for e in (0, 127)))
FRAMES = tuple(templates.frame(i) for i in MASKS)
SITES = sites.SITES
position, variants = sites.position, sites.variants
TARGET = ("user", "assistant", "late")
CONTROL = ("early", "markers")
REGIONS = (*TARGET, *CONTROL, "active")
VALUES = ("none", "all", *REGIONS, *("no_" + s for s in REGIONS))
BINARY = ("none", "all")
JOINT = ("no_active", "no_border")
PAIRS = (
    tuple((k, v) for v in VALUES for k in BINARY)
    + tuple((v, v) for v in JOINT)
    + (("none", "no_border"),)
    + tuple((k, "none") for k in JOINT)
)
CORNERS = tuple((q, 0, k, v) for k, v in PAIRS for q in (0, 1)) + tuple(
    (q, 1, k, v) for k in BINARY for v in BINARY for q in (0, 1)
)


def arm(q, g, k, v):
    return sites.arm(7, q, g, k, v)


CONDITIONS = {
    "base": (0, 0, "none", "none"),
    "swap": (1, 0, "all", "all"),
    **{"put_" + s: (0, 0, "none", s) for s in TARGET},
    **{"back_" + s: (1, 0, "all", "no_" + s) for s in TARGET},
}
DROPS = ("M", "L", "D", "MD")
NAMES = (
    *(arm(*k) for k in CORNERS),
    *(k + "." + part for k in CONDITIONS for part in DROPS),
    "flip",
    "query",
    "layout",
    "matchQ",
    "matchL",
    *("only_" + k for k in CONDITIONS if "_" in k),
    "restoreD",
    "restoreRest",
)

# Positive directions are always tested alongside their negatives.
LOCAL = (
    "total",
    "opposite",
    *(
        side + "." + k
        for side in ("put", "back")
        for k in (*REGIONS, "excess34", "excess59", "half", "halfActive", "lead")
    ),
    "border",
)
EFFECTS = (
    "flip",
    "overL",
    "overQ",
    "D",
    "offset",
    "restoreD",
    "overRest",
    *(
        side + "." + site + "." + k
        for side in ("put", "back")
        for site in TARGET
        for k in ("change", "viaD", "viaRest", "D", "L", "M", "offset")
    ),
)
ENDPOINT = ("lead", "D", "overL", "border", "loss", "recovery")
EDGES = tuple((j, 0, 2 + 2 * j) for j in range(7)) + tuple(
    (j, 3 + 2 * j, 1) for j in range(7)
)
TAILS = 2 * (
    384 * (3 * len(LOCAL) + 2 * len(EFFECTS))
    + 3 * 2 * (len(EDGES) + 1) * 2 * len(ENDPOINT)
    + 3 * 2 * 2 * 5
)
PLAN = {
    "study": 694,
    "seed": SEED,
    "prior": lab_plan.digest(previous.PLAN),
    "masks": MASKS,
    "frames": FRAMES,
    "sites": SITES,
    "conditions": CONDITIONS,
    "corners": CORNERS,
    "names": NAMES,
    "local": LOCAL,
    "effects": EFFECTS,
    "edges": EDGES,
    "questions": ENDPOINT,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "694": "Use 192 fresh stems disjoint through 688, 96 in each block. Same stems in all sixteen prompt masks, all BX/XB, XY/YX and descriptive BB/XX variants, both cues and placements. Four batches of four wordings, crossing the same three job IDs. Verify indices on all 128 possible templates. Keep all cells including baseline failures. No model selection.",
    "695": "Layer 35, final token, gated head 7. Compute the 664 Q by K by V interaction J for V at 58,61,separately and jointly, 34+38,59+60 and active sites. Primary live MLP, diagnostic fixed 35 MLP and direct postgate linear gap. Test both gate reversals, native gate insertion, restoration (total minus complement), exceeding both paired controls and half of total, identifying a dominant path only if active also exceeds half for both signs of edit. For joint KV border restoration compare with half of joint active restoration. Keep cue and order fixed for all site comparisons.",
    "696": "For natural, swapped QKV (gate native), V-only insertions and V-only restorations using 58,61,both, resolve M Q L D over the four corresponding outputs. Remove uppercase projections of M,L,D,MD before o_proj. Report D and M two-player order averages conditioned on Q and L staying present, L removed alone. Offset is -phiM-phiD/2. For insertions use base minus edit, for restorations edit minus swap. Compare changes in these contributions. Separately transfer only the full D change into base or swap. Test the signed gap effect, D-only, remaining difference, and a D-only vs complementary rescue from swap back to native. Native sign reversal against equal displacement Q and L controls must match each BF16 norm within 5 percent. No unique component inference from nonadditivity.",
    "697": "Frame endpoints and seven changes in both contexts, oriented toward the second wording. Analyze by panel, block and cue on 96 matched stems averaging placements. Effects are insertion J58-J61, native phiD, D reversal loss minus matched L loss, border restoration minus half active, loss of original strict wins after QKV swap, same-item recovery by both positions. Consistent factor requires same signed significance in both contexts, both blocks and both unequal panels per cue. Expect smaller lead, larger first overL, larger last border, more swap losses for sequence. Test last vs first border and first vs last overL within list. Track native first vs second margin <=1 and >1, prior runner, ties, opposite endpoint and per-item paired 58/61 rescue and new errors. Describe sparse events only.",
    "originals": "For each panel/block/placement test sequence minus list in first overL, last border and cue-average swap loss, plus list first minus last border and last minus first overL. Native flip uses matched Q and L. Rest is complementary change evaluated with native D replaced by swapped D in the native output. Classify near-margin transitions under QKV swap and D flip separately.",
    "inference": "All four originals must pass strict 80/96, quarterly 17/24 and positive mean margin per quarter. Each directional test needs mean positive, positive net signs in every quarter and exact sign tail excluding ties < .025/524288. Full path requires every condition in both unequal panels. Bootstrap 10000 paired resamples by stem within each block. Alternative local and fixed effects do not rescue a live failure.",
}


@lru_cache(maxsize=1)
def stems():
    extra = []
    prior = previous.previous
    for _ in range(5):
        extra.extend(prior.stems())
        prior = prior.last
    used = {
        frozenset(x)
        for s in previous.stems()
        for pair in previous.pairs.layouts(s)
        for x in pair
    }

    def unseen(w):
        rows = variants(w)
        return () if any(frozenset(x) in used for row in rows for x in row) else rows

    return previous.reserve.reserve(SEED, extra, layouts=unseen)


class Shard:
    ROOT, CELLS, NAMES, READS, HEADS = ROOT, CELLS, NAMES, READS, HEADS
    position = staticmethod(position)

    def __init__(self, part):
        check(type(part) is int and 0 <= part < SHARDS, "wording shard")
        self.part = part
        self.PLAN = dict(PLAN, study=694 + part, shard=part)
        self.inputs = f"pivot-phrasing-{part}-inputs.json"

    def indices(self, i):
        check(0 <= i < CELLS, "row")
        return i // 24, i // 8 % 3, self.part * 4 + i // 2 % 4, i % 2

    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]

    def rival(self, i):
        _, c, _, q = self.indices(i)
        return [
            [w[5 * (1 - q)] if c != 1 else row[1 - z][0] for z, w in enumerate(row)]
            for row in self.words(i)
        ]

    def encode(self, tok, job):
        check(job in range(3), "job")
        sites.lines.verify_tokens(tok)
        encode = templates.task.encode
        templates.audit(
            lambda text: encode(tok, "ABCDEF", ((text, ("first", "last")),))
        )
        out = []
        for i in range(CELLS):
            _, _, w, q = self.indices(i)
            template = ((FRAMES[w], (("first", "last")[q], "last")),)
            ref = encode(tok, "ABCDEF", template)[0]
            rows = []
            for pair in self.words(i)[job::3]:
                for word in pair:
                    row = ref.copy()
                    row[40:56:3] = [ord(c) - 33 for c in word]
                    check(row == encode(tok, word, template)[0], "letter tokens")
                    rows.append(row)
            check(len(rows) == 64, "coverage")
            if q:
                for a, b in zip(out[-1], rows, strict=True):
                    check(
                        [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
                        == [23],
                        "cue",
                    )
            out.append(rows)
        return out

    def spec(self):
        v = previous.spec()
        check(
            v == json.loads((ROOT / "pivot-graft-inputs.json").read_bytes())
            and TAILS <= FAMILY,
            "prior design",
        )
        return {
            "index": v["index"],
            "previous": lab_plan.digest(v),
            "plan": lab_plan.digest(self.PLAN),
            "block": self.part,
            "pairs": lab_plan.digest(stems()),
        }


def shard(dest):
    d = Shard(int(dest.name.split("-")[-1]) - 694)
    check(dest.name == "pivot-" + str(d.PLAN["study"]), "destination")
    return d


if __name__ == "__main__":
    for j in range(SHARDS):
        part = Shard(j)
        with (ROOT / part.inputs).open("x") as f:
            print(json.dumps(part.spec(), indent=2), file=f)
