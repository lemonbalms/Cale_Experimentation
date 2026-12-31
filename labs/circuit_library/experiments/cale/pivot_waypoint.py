"""Paired residual changes upstream of the two late KV locations in head seven."""

import json
from functools import lru_cache
from itertools import product

from experiments.cale import lab_plan
from experiments.cale import pivot_diction as prev
from experiments.cale.causal_stats import check

ROOT, HEADS, CELLS = prev.ROOT, prev.HEADS, prev.CELLS
SEED, DRAWS, FAMILY = 778702, 10000, 1048576
SITES = prev.REGIONS
# Incoming residuals after the layer-1 PLE. No other input differs downstream.
LAYERS = (2, 8, 16, 24, 30, 34, 35)
PATCHES = tuple(product(LAYERS, SITES))
CUES = ("same", *prev.TERMS)
OUTCOMES = ("end", "listSecond", "sequenceSecond")
ROUTES = ("open", "closed", "only")
COMPARE = ("early", "markers")
FIELDS = ("put", "back", "putHalf", "backHalf", "turn", "return")


# At 35 all selected changes are exact pointwise replacements. Clamping
# 58/61 cancels late, retains the others. Only 58/61 does the converse.
def routes(layer, site):
    return ROUTES if layer != 35 and site in ("word", "late") else ("open",)


ARMS = (
    "home",
    "away",
    *(
        f"{layer}.{site}.{way}.{route}"
        for layer, site in PATCHES
        for way in ("put", "back")
        for route in routes(layer, site)
    ),
)
# The six-term route tests are
# supplemented by 4 control and 6 mediation contrasts for each focal site.
KEYS = (
    "home",
    "away",
    "total",
    *(
        f"{layer}.{site}.{route}.{key}"
        for layer, site in PATCHES
        for route in (ROUTES if site in ("word", "late") else ("open",))
        for key in FIELDS
    ),
    *(
        f"{layer}.{site}.{way}.{control}"
        for layer in LAYERS
        for site in ("word", "late")
        for way in ("put", "back")
        for control in (*COMPARE, "blocked", "halfBlocked", "onlyVsRest")
    ),
)
TAILS = 2 * 24 * 3 * len(OUTCOMES) * len(KEYS)
PLAN = {
    "prior": lab_plan.digest(prev.PLAN),
    "layers": LAYERS,
    "sites": SITES,
    "arms": ARMS,
    "seed": SEED,
    "corners": CUES,
    "outcomes": OUTCOMES,
    "keys": KEYS,
    "tails": TAILS,
    "family": FAMILY,
    "draws": DRAWS,
    "frames": prev.FRAMES,
    "702": "Use 192 previously unused sets, two separate 96-set blocks in each of the two 698 backgrounds. Compare the same 64 tokens, changing 18 (word) and 23 (cue) separately. No selection. After layer 1, intervene at each listed layer input in the residual at 18, 58+61, 34+38 or 59+60. Exchange across wordings within cue, recompute to layer 35. After PLE each reverse source is the exact complementary intervention. Verify both native paths, position identity before each patch, exact unhooking and BF16 expert-grid audits. Save raw QG at 63 and K,V for all positions.",
    "703": "Use those four signals inside layer 35 head 7 only. Keep recipient indexer, other heads, gain and residual intact. Compare the open route to closing late K,V at the recipient, and sending only the changed late K,V into the recipient. These two extra routes apply to the focal word and late sites. For the reverse operation (restore a site in the fully exchanged run), clamp or isolate relative to the fully exchanged run. At layer 35 derive degenerate controls by exact identity. Use native gate per arm for the eight Q-K-V cue contrasts of 698. Recompute live MLP35 and layers 36-39. Also measure the genuine full-network output after the residual exchange with no restrictions on other paths and the true unedited logits. Keep these distinct.",
    "704": "F is list minus sequence of the 58 minus 61 interaction. Baseline lead means must be positive for list and negative for sequence, and F(home), -F(away), total must pass. For each route require put=F(home)-F(put), back=F(back)-F(away), both minus half total, -F(put) and F(back) positive. An open crossing needs all six, and put and back larger than both open location controls for focal sites. For mediation also require only crosses all six, and blocking removes more than half of the open transfer on each side, with only exceeding closed on each side. Report first sampled crossing and all reversals, not a continuous onset claim. Do not select layers by validation effects.",
    "705": "Score target-opposite, and target versus each of the two original vocabulary second IDs held fixed across both wordings and all edits. Same unique-win pairs in both runner comparisons, zero elsewhere. Count tied runners separately. Track all unique winner transitions of the unmodified cue and direct network by arm. Score gains and losses descriptively. Two placements averaged within each stem, also test both placements individually. Require all 16 unequal-end cells per outcome, BB/XX descriptive. Eligibility as 698 (>=80/96 and each quarter >=17/24 with positive mean target margin, all eight original conditions). Exact nonzero one-sided sign tests in both directions p < .025/1048576, mean and quarter sign excess in that direction. Resample 10000 times by stem within each block. Preserve failures. No claim of exclusive mediation or persistent storage.",
}


@lru_cache(maxsize=1)
def stems():
    reference = prev.prev.previous
    prior = reference.previous
    extra = [*prev.stems(), *prev.prev.stems()]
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
        rows = prev.prev.variants(w)
        return () if any(frozenset(x) in used for row in rows for x in row) else rows

    return reference.reserve.reserve(SEED, extra, layouts=clean)


class Shard(prev.Shard):
    def __init__(self, part):
        super().__init__(part)
        self.PLAN = dict(PLAN, study=702 + part, background=part)
        self.inputs = f"pivot-waypoint-{part}-inputs.json"

    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [prev.prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]

    def spec(self):
        previous = [prev.Shard(i).spec() for i in (0, 1)]
        check(
            all(
                v == json.loads((ROOT / prev.Shard(i).inputs).read_bytes())
                for i, v in enumerate(previous)
            )
            and TAILS < FAMILY,
            "frozen design",
        )
        return {
            "index": previous[0]["index"],
            "block": self.part,
            "previous": lab_plan.digest(previous),
            "plan": lab_plan.digest(self.PLAN),
            "pairs": lab_plan.digest(stems()),
        }


def shard(dest):
    part = Shard(int(dest.name.split("-")[-1]) - 702)
    check(dest.name == f"pivot-{702 + part.part}", "folder")
    return part


if __name__ == "__main__":
    for j in (0, 1):
        p = Shard(j)
        with (ROOT / p.inputs).open("x") as f:
            print(json.dumps(p.spec(), indent=2), file=f)
