"""Freeze the full-vocabulary answer transfer test before looking at new rows."""

import json
from functools import lru_cache

from experiments.cale import lab_plan
from experiments.cale import pivot_waypoint as prev
from experiments.cale.causal_stats import check

ROOT, CELLS = prev.ROOT, prev.CELLS
SEED, DRAWS, FAMILY = 778706, 10000, 4096
SITES = {**prev.SITES, "user": (58,), "assistant": (61,)}
DIRECT = ("native", *SITES)
LAYERS = tuple(range(34, 40))
# Partition a genuine unrestricted joint exchange between two residual sites.
# At each boundary restore the original component in the edit or inject
# the changed component in the original. Keep nonlinear downstream layers live.
GROUPS = {
    "h7": (7,),
    "h6": (6,),
    "bank0": tuple(range(8)),
    "bank1": tuple(range(8, 16)),
    "all": tuple(range(16)),
}
CUTS = {
    **{f"last{i}": i for i in LAYERS[:-1]},
    **{f"read{i}": i for i in LAYERS},
    **{f"heads.{key}": 35 for key in GROUPS},
    **{f"final.{key}": 35 for key in GROUPS},
}
PATHS = (
    "native",
    "late",
    *(k + "." + side for k in CUTS for side in ("only", "closed")),
)
SCORES = ("target", "near", "far", "winner", "second", "top", "next", "above", "equal")
PLAN = {
    "prior": lab_plan.digest(prev.PLAN),
    "seed": SEED,
    "sites": SITES,
    "paths": PATHS,
    "cuts": CUTS,
    "heads": GROUPS,
    "scores": SCORES,
    "family": FAMILY,
    "draws": DRAWS,
    "706": "192 disjoint sets. Both 698 contexts, prompts differ only at token 18, questions at 23. After layer 33 swap listed sites in both directions across wordings, then rerun all layers. Reinsert originals and verify permutation, unhooking, BF16 expert packing, private state hashes. Record full-vocabulary top two and strict rank of target including tie size. Near is the next inward letter (43/52), far is the other endpoint (equal-end panels use the peer target). Keep originally wrong rows throughout.",
    "707": "Primary: both strict decisions reverse within each pair where exactly one wording originally wins. Count all such pairs and one-sided changes. Also classify tied winners, specific wrong tokens, originally both-correct losses, net gains, exchanged exact IDs, and transitions across the fixed target-near and target-far margins. Compare late with word, both matched pairs, and both single sites. Require a simultaneous reversal in each independent 96-set block per context for descriptive replication. For superiority also require positive mean and one-sided sign test p < .025/4096 after summing within stem, separately by context. No evidence from ties alone.",
    "708": "Repeat native and joint logits from sealed layer-34 inputs. For every cut send only the edited component through the clean branch, and restore that component in the joint edit (closed). last = residual at position 63 after layer, read = attention output at 63 before residual gain, heads = input to output projection at all positions of layer 35, final = same at position 63 only. Rerun live suffix. Include 7, matched 6, both banks and all heads. Audit exact restoration, complement and endpoint identities. No selection of edits from observed errors.",
    "709": "Primary arms as 707, unequal endpoints, both placements, both questions. Conditional on the same original asymmetric pairs count both reversals by arm and overlap with late. Separately measure movement toward the other wording over ALL rows. For each fixed near and far gap let d=donor-native, u=arm-native. Use d^2-(u-d)^2 by stem, mean normalized by pooled d^2. A cut needs positive late, only above half late, closed below half late and only above closed. For decisions require both original reversals retained by only and removed by closing on more than half of late reversals (joint event), also more than half using only minus all closed reversals. For each test require both block means positive and p < .025/4096 on 192 independent nonzero-filtered stem sums by context. Report each context separately. Eligibility as 702 across all unequal-end original conditions. Equal endpoints descriptive only. Resample paired stems within blocks 10000 times. Do not infer exclusive mediation, weight storage or generalization outside this task.",
}


@lru_cache(maxsize=1)
def stems():
    reference = prev.prev.prev.previous
    prior = reference.previous
    extra = [*prev.stems(), *prev.prev.stems(), *prev.prev.prev.stems()]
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
        rows = prev.prev.prev.variants(w)
        return () if any(frozenset(x) in used for row in rows for x in row) else rows

    return reference.reserve.reserve(SEED, extra, layouts=clean)


class Shard(prev.Shard):
    def __init__(self, part):
        super().__init__(part)
        self.PLAN = dict(PLAN, study=706 + part, background=part)
        self.inputs = f"pivot-neighbor-{part}-inputs.json"

    def words(self, i):
        b, c, _, _ = self.indices(i)
        return [prev.prev.prev.variants(s)[c] for s in stems()[96 * b : 96 * (b + 1)]]

    def spec(self):
        previous = [prev.Shard(i).spec() for i in (0, 1)]
        check(
            all(
                v == json.loads((ROOT / prev.Shard(i).inputs).read_bytes())
                for i, v in enumerate(previous)
            ),
            "frozen predecessor",
        )
        return {
            "index": previous[0]["index"],
            "block": self.part,
            "previous": lab_plan.digest(previous),
            "plan": lab_plan.digest(self.PLAN),
            "pairs": lab_plan.digest(stems()),
        }


def shard(dest):
    part = Shard(int(dest.name.split("-")[-1]) - 706)
    check(dest.name == f"pivot-{706 + part.part}", "folder")
    return part


if __name__ == "__main__":
    for j in (0, 1):
        p = Shard(j)
        with (ROOT / p.inputs).open("x") as f:
            print(json.dumps(p.spec(), indent=2), file=f)
